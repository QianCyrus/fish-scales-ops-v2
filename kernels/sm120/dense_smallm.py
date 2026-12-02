"""SM120 (RTX 5090 / sm_120a) decode-band small-M (M <= 64) MXFP8 dense GEMM kernels (optimized).

Implements high-bandwidth Swap-AB tensor-core GEMV/small-M kernels with:
- 8 warps splitting K inside each CTA (deterministic SMEM reduction, zero global workspace)
- K-permuted 64-bit streaming weight loads (ld.global.nc.L1::no_allocate.v2.u32) directly
  into an 8-slot software-prefetched register ring with deferred scale shifts (zero load-use stalls)
- Zero-waste valid-row-only activation staging (m_valid rows only; 8x less work at M=1):
  - G2 bf16x: 128-bit coalesced ldg128_nc + abs.bf16x2/max.bf16x2 + division-free UE8M0 +
    Blackwell mul.rn.f32x2/cvt.e4m3x2 + st.shared.v2.u32 (bit-identical to quantize_1x32_packed)
  - G1 prequant: single-commit cp.async.cg (16B) + cp.async.ca (4B scales)
- Dedicated RT=1 (16 N-rows/CTA, CB=160 -> K<=5120 resident) kernels for N // 16 <= sm_count * 2
  so N=1280..5120 saturate all 170 SMs at up to 2 CTAs/SM (preferred_smem_carveout=100)
- Full interface v1 epilogue (bias +0.0 -> -0.0 rule, erf-GELU, residual) with 0-ULP parity

Exports:
- dense_smallm_bf16x_m8_rt1_sm120    (G2, M in 1..8,  NC=1, RT=1, CB=160, 46.5 KiB SMEM, 2 CTAs/SM)
- dense_smallm_prequant_m8_rt1_sm120 (G1, M in 1..8,  NC=1, RT=1, CB=160, 46.5 KiB SMEM, 2 CTAs/SM)
- dense_smallm_bf16x_m8_sm120        (G2, M in 1..8,  NC=1, RT=2, CB=128, 43.25 KiB SMEM, 2 CTAs/SM)
- dense_smallm_prequant_m8_sm120     (G1, M in 1..8,  NC=1, RT=2, CB=128, 43.25 KiB SMEM, 2 CTAs/SM)
- dense_smallm_bf16x_sm120           (G2, M in 1..64, NC=4, RT=1, CB=32,  34 KiB SMEM, grid.y=1..2, 2 CTAs/SM)
- dense_smallm_prequant_sm120        (G1, M in 1..64, NC=4, RT=1, CB=32,  34 KiB SMEM, grid.y=1..2, 2 CTAs/SM)

Never add `from __future__ import annotations` in any file under kernels/.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    add_rn_f32,
    apply_dense_epilogue,
    bf16_u16_to_f32,
    cp_async4_ca,
    cp_async16,
    gather_scale_word_16lanes,
    ldg128_nc,
    ldg32_nc,
    ldg64_nc_noalloc,
    lds8,
    lds64,
    lds_f32,
    sts32,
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
from kernels.common.sync import pdl_prologue

_THREADS = 256
_KW = 8
_RED_STRIDE = 20

# m8 RT=1 layout (NC=1, M_TILE=8, RT=1, K_ROWS=16, CB=160 -> K<=5120 resident; 2 CTAs/SM = 95232 B <= 99 KiB)
_M8_RT1_MTILE = 8
_M8_RT1_RT = 1
_M8_RT1_KROWS = 16
_M8_RT1_CB = 160
_M8_RT1_RS = _M8_RT1_CB * 32 + 32               # 5152 bytes (% 16 == 0, % 128 == 32 -> bank-conflict-free)
_M8_RT1_XQ_BYTES = _M8_RT1_MTILE * _M8_RT1_RS   # 41216
_M8_RT1_XB_BYTES = _M8_RT1_MTILE * _M8_RT1_CB   # 1280
_M8_RT1_RED_BYTES = _KW * _M8_RT1_RT * _M8_RT1_MTILE * _RED_STRIDE * 4  # 5120
_M8_RT1_SMEM_BYTES = _M8_RT1_XQ_BYTES + _M8_RT1_XB_BYTES + _M8_RT1_RED_BYTES  # 47616 <= 49152

# m8 RT=2 layout (NC=1, M_TILE=8, RT=2, K_ROWS=32, CB=128 -> K<=4096 resident; 2 CTAs/SM = 88576 B <= 99 KiB)
_M8_MTILE = 8
_M8_RT = 2
_M8_KROWS = 32
_M8_CB = 128
_M8_RS = _M8_CB * 32 + 32               # 4128 bytes (% 128 == 32 -> bank-conflict-free)
_M8_XQ_BYTES = _M8_MTILE * _M8_RS       # 33024
_M8_XB_BYTES = _M8_MTILE * _M8_CB       # 1024
_M8_RED_BYTES = _KW * _M8_RT * _M8_MTILE * _RED_STRIDE * 4  # 10240
_M8_SMEM_BYTES = _M8_XQ_BYTES + _M8_XB_BYTES + _M8_RED_BYTES  # 44288 <= 49152

# m64 layout (2 CTAs/SM <= 49152 B):
# - m_cur <= 16 fast path: NC=2, M_TILE=16, RT=1, CB=64 -> XQ(33280) + XB(1024) + RED(10240) = 44544 B (separate red!)
# - m_cur > 16 path:       NC=4, M_TILE=32, RT=1, CB=32 -> XQ(33792) + XB(1024) = 34816 B (red=20480 aliases 0)
_M64_M16_MTILE = 16
_M64_M16_CB = 64
_M64_M16_RS = _M64_M16_CB * 32 + 32               # 2080 bytes (% 128 == 32 -> bank-conflict-free)
_M64_M16_XQ_BYTES = _M64_M16_MTILE * _M64_M16_RS  # 33280
_M64_M16_XB_BYTES = _M64_M16_MTILE * _M64_M16_CB  # 1024
_M64_M16_RED_BYTES = _KW * 1 * _M64_M16_MTILE * _RED_STRIDE * 4  # 10240

_M64_MTILE = 32
_M64_RT = 1
_M64_KROWS = 16
_M64_CB = 32
_M64_RS = _M64_CB * 32 + 32             # 1056 bytes (% 128 == 32 -> bank-conflict-free)
_M64_XQ_BYTES = _M64_MTILE * _M64_RS    # 33792
_M64_XB_BYTES = _M64_MTILE * _M64_CB    # 1024
_M64_SMEM_BYTES = _M64_M16_XQ_BYTES + _M64_M16_XB_BYTES + _M64_M16_RED_BYTES  # 44544 <= 49152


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


# =============================================================================
# Shared Activation Staging Helpers (Valid-Rows-Only, Division-Free Fast Paths!)
# =============================================================================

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
    """Stage ONLY valid rows [0..m_valid-1] via single-commit cp.async16 + cp.async4_ca scales.

    Uses zero-division bitshift + pointer-increment fast paths for full power-of-2 chunks
    (nbc == 32 / 64 / 128).
    """
    gX_base = cutlass.Uint64(X_u8.iterator.toint())
    gSX_base = cutlass.Uint64(SX_i32.iterator.toint())
    k_b0_bytes = cutlass.Int64(chunk_b0 << cutlass.Int32(5))
    kp0 = chunk_b0 >> cutlass.Int32(2)
    src16 = cutlass.Int32(16)
    src4 = cutlass.Int32(4)

    use_fast = cutlass.Int32(0)
    if cutlass.const_expr(CB == 32):
        if nbc == cutlass.Int32(32):
            use_fast = cutlass.Int32(1)
            u = tidx & cutlass.Int32(63)
            mr = tidx >> cutlass.Int32(6)
            g_addr = gX_base + cutlass.Uint64(
                cutlass.Int64(m_base + mr) * cutlass.Int64(K) + k_b0_bytes + cutlass.Int64(u << cutlass.Int32(4))
            )
            s_addr = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(RS) + (u << cutlass.Int32(4)))
            g_step = cutlass.Uint64(cutlass.Int64(K) << cutlass.Int64(2))
            s_step = cutlass.Uint32(4 * RS)
            while mr < m_valid:
                cp_async16(s_addr, g_addr, src16)
                g_addr = g_addr + g_step
                s_addr = s_addr + s_step
                mr = mr + cutlass.Int32(4)

            q = tidx & cutlass.Int32(7)
            mr_s = tidx >> cutlass.Int32(3)
            if mr_s < m_valid:
                g_sf_addr = gSX_base + cutlass.Uint64(
                    (cutlass.Int64(kp0 + q) * cutlass.Int64(m_pad) + cutlass.Int64(m_base + mr_s)) << cutlass.Int64(2)
                )
                s_sf_addr = xs_b_base + cutlass.Uint32(mr_s * cutlass.Int32(CB) + (q << cutlass.Int32(2)))
                cp_async4_ca(s_sf_addr, g_sf_addr, src4)

    if cutlass.const_expr(CB == 64):
        if nbc == cutlass.Int32(64):
            use_fast = cutlass.Int32(1)
            u = tidx & cutlass.Int32(127)
            mr = tidx >> cutlass.Int32(7)
            g_addr = gX_base + cutlass.Uint64(
                cutlass.Int64(m_base + mr) * cutlass.Int64(K) + k_b0_bytes + cutlass.Int64(u << cutlass.Int32(4))
            )
            s_addr = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(RS) + (u << cutlass.Int32(4)))
            g_step = cutlass.Uint64(cutlass.Int64(K) << cutlass.Int64(1))
            s_step = cutlass.Uint32(2 * RS)
            while mr < m_valid:
                cp_async16(s_addr, g_addr, src16)
                g_addr = g_addr + g_step
                s_addr = s_addr + s_step
                mr = mr + cutlass.Int32(2)

            q = tidx & cutlass.Int32(15)
            mr_s = tidx >> cutlass.Int32(4)
            if mr_s < m_valid:
                g_sf_addr = gSX_base + cutlass.Uint64(
                    (cutlass.Int64(kp0 + q) * cutlass.Int64(m_pad) + cutlass.Int64(m_base + mr_s)) << cutlass.Int64(2)
                )
                s_sf_addr = xs_b_base + cutlass.Uint32(mr_s * cutlass.Int32(CB) + (q << cutlass.Int32(2)))
                cp_async4_ca(s_sf_addr, g_sf_addr, src4)

    if cutlass.const_expr(CB >= 128):
        if nbc == cutlass.Int32(128):
            use_fast = cutlass.Int32(1)
            u = tidx
            mr = cutlass.Int32(0)
            g_addr = gX_base + cutlass.Uint64(
                cutlass.Int64(m_base) * cutlass.Int64(K) + k_b0_bytes + cutlass.Int64(u << cutlass.Int32(4))
            )
            s_addr = xs_q_base + cutlass.Uint32(u << cutlass.Int32(4))
            g_step = cutlass.Uint64(cutlass.Int64(K))
            s_step = cutlass.Uint32(RS)
            while mr < m_valid:
                cp_async16(s_addr, g_addr, src16)
                g_addr = g_addr + g_step
                s_addr = s_addr + s_step
                mr = mr + cutlass.Int32(1)

            q = tidx & cutlass.Int32(31)
            mr_s = tidx >> cutlass.Int32(5)
            if mr_s < m_valid:
                g_sf_addr = gSX_base + cutlass.Uint64(
                    (cutlass.Int64(kp0 + q) * cutlass.Int64(m_pad) + cutlass.Int64(m_base + mr_s)) << cutlass.Int64(2)
                )
                s_sf_addr = xs_b_base + cutlass.Uint32(mr_s * cutlass.Int32(CB) + (q << cutlass.Int32(2)))
                cp_async4_ca(s_sf_addr, g_sf_addr, src4)

    if use_fast == cutlass.Int32(0):
        units_per_row = nbc << cutlass.Int32(1)
        total_units = m_valid * units_per_row
        it = tidx
        while it < total_units:
            mr = cutlass.Int32(0)
            u = it
            if m_valid > cutlass.Int32(1):
                mr = it // units_per_row
                u = it - mr * units_per_row
            m = m_base + mr
            g_addr = gX_base + cutlass.Uint64(
                cutlass.Int64(m) * cutlass.Int64(K) + k_b0_bytes + cutlass.Int64(u << cutlass.Int32(4))
            )
            s_addr = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(RS) + (u << cutlass.Int32(4)))
            cp_async16(s_addr, g_addr, src16)
            it = it + cutlass.Int32(_THREADS)

        wpr = nbc >> cutlass.Int32(2)
        total_words = m_valid * wpr
        it = tidx
        while it < total_words:
            mr = cutlass.Int32(0)
            q = it
            if m_valid > cutlass.Int32(1):
                mr = it // wpr
                q = it - mr * wpr
            m = m_base + mr
            g_sf_addr = gSX_base + cutlass.Uint64(
                (cutlass.Int64(kp0 + q) * cutlass.Int64(m_pad) + cutlass.Int64(m)) << cutlass.Int64(2)
            )
            s_sf_addr = xs_b_base + cutlass.Uint32(mr * cutlass.Int32(CB) + (q << cutlass.Int32(2)))
            cp_async4_ca(s_sf_addr, g_sf_addr, src4)
            it = it + cutlass.Int32(_THREADS)

    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier()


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
    """Quantize and stage ONLY valid rows [0..m_valid-1] using 128-bit ldg128_nc (16 half-warps/CTA).

    Each 16-lane half-warp processes 128 bf16 elements (4 blocks of 32 = 1 int32 scale word):
    4 lanes/block -> 2 butterfly shuffles, division-free UE8M0, Blackwell f32x2 quantize, st.shared.v2.u32.
    """
    hw_id = tidx >> cutlass.Int32(4)       # 0..15 (16 half-warps per 256-thread CTA)
    sub_lane = tidx & cutlass.Int32(15)    # 0..15 (4 lanes per 32-element MXFP8 block)
    wpr = nbc >> cutlass.Int32(2)          # 128-element groups per row in this chunk
    total_hw = m_valid * wpr
    # Round up to even half-warps so all 32 lanes of every warp execute shfl.sync uniformly
    total_hw_even = (total_hw + cutlass.Int32(1)) & cutlass.Int32(-2)
    kp0 = chunk_b0 >> cutlass.Int32(2)
    gX_base = cutlass.Uint64(X_i64.iterator.toint())
    row_bytes = cutlass.Int64(K) << cutlass.Int64(1)

    hw = hw_id
    while hw < total_hw_even:
        mr = cutlass.Int32(0)
        q = cutlass.Int32(0)
        my_ax = cutlass.Float32(0.0)
        x0 = cutlass.Float32(0.0)
        x1 = cutlass.Float32(0.0)
        x2 = cutlass.Float32(0.0)
        x3 = cutlass.Float32(0.0)
        x4 = cutlass.Float32(0.0)
        x5 = cutlass.Float32(0.0)
        x6 = cutlass.Float32(0.0)
        x7 = cutlass.Float32(0.0)

        if hw < total_hw:
            if m_valid == cutlass.Int32(1):
                mr = cutlass.Int32(0)
                q = hw
            else:
                div_done = cutlass.Int32(0)
                if cutlass.const_expr(CB == 32):
                    if wpr == cutlass.Int32(8):
                        mr = hw >> cutlass.Int32(3)
                        q = hw & cutlass.Int32(7)
                        div_done = cutlass.Int32(1)
                if cutlass.const_expr(CB == 64):
                    if wpr == cutlass.Int32(16):
                        mr = hw >> cutlass.Int32(4)
                        q = hw & cutlass.Int32(15)
                        div_done = cutlass.Int32(1)
                if cutlass.const_expr(CB >= 128):
                    if wpr == cutlass.Int32(32):
                        mr = hw >> cutlass.Int32(5)
                        q = hw & cutlass.Int32(31)
                        div_done = cutlass.Int32(1)
                if div_done == cutlass.Int32(0):
                    mr = hw // wpr
                    q = hw - mr * wpr
            m = m_base + mr
            kp = kp0 + q
            g_addr = gX_base + cutlass.Uint64(
                cutlass.Int64(m) * row_bytes + cutlass.Int64((kp << cutlass.Int32(8)) + (sub_lane << cutlass.Int32(4)))
            )
            w0, w1, w2, w3 = ldg128_nc(g_addr)
            my_ax = fmax_f32(abs_max_bf16x4_f32(w0, w1), abs_max_bf16x4_f32(w2, w3))
            x0, x1 = unpack_bf16x2_to_f32_pair(w0)
            x2, x3 = unpack_bf16x2_to_f32_pair(w1)
            x4, x5 = unpack_bf16x2_to_f32_pair(w2)
            x6, x7 = unpack_bf16x2_to_f32_pair(w3)

        # Uniform 4-lane butterfly max reduction (offsets 1, 2 stay inside each 4-lane block)
        ax = fmax_f32(my_ax, shfl_bfly_f32(my_ax, cutlass.Int32(1)))
        ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(2)))
        amax = fmax_f32(ax, cutlass.Float32(1e-10))
        qs, byte_v, _ = e8m0_from_amax_ue8m0(amax)
        fp0 = fp8x4_from_scaled_f32(x0, x1, x2, x3, qs)
        fp1 = fp8x4_from_scaled_f32(x4, x5, x6, x7, qs)
        packed_w = gather_scale_word_16lanes(byte_v)

        if hw < total_hw:
            q_addr = xs_q_base + cutlass.Uint32(mr * cutlass.Int32(RS) + (q << cutlass.Int32(7)) + (sub_lane << cutlass.Int32(3)))
            _sts64_u32(q_addr, fp0, fp1)
            if sub_lane == cutlass.Int32(0):
                sts32(xs_b_base + cutlass.Uint32(mr * cutlass.Int32(CB) + (q << cutlass.Int32(2))), packed_w)

        hw = hw + cutlass.Int32(16)
    cute.arch.barrier()


# =============================================================================
# Shared Compute + Deterministic SMEM Reduction Helpers
# =============================================================================

@cute.jit
def _smallm_m8_rt1_chunk_mma(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    tg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    """RT=1 (16 N-rows/CTA) Swap-AB MMA with 8-step register weight prefetch ring and deferred scale shift."""
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))

    b_rem = nbc - wk
    j_valid = cutlass.Int32(0)
    if b_rem > cutlass.Int32(0):
        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

    if j_valid > cutlass.Int32(0):
        gW_base = cutlass.Uint64(W_u8.iterator.toint())
        gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
        n0 = tg * cutlass.Int32(_M8_RT1_KROWS)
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
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))  # 2 * N * 4 bytes

        xq_ptr = xs_q_base + cutlass.Uint32(g * cutlass.Int32(_M8_RT1_RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(g * cutlass.Int32(_M8_RT1_CB) + wk)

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

        # Prologue: issue up to 8 weight steps back-to-back (zero dependency stalls!)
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

        w_ptr = w_ptr + cutlass.Uint64(2048)
        sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(3))

        # Steady-state branchless 8-step ring (K=4096 runs 1 full branchless pass + 1 tail!)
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
                rws[u] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)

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
            sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(3))
            xq_ptr = xq_ptr + cutlass.Uint32(2048)
            xb_ptr = xb_ptr + cutlass.Uint32(64)
            jj = jj + cutlass.Int32(8)

        # Tail loop (consumes remaining 1..15 steps, at most 2 iterations)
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
                        rws[u] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)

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
            sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(3))
            xq_ptr = xq_ptr + cutlass.Uint32(2048)
            xb_ptr = xb_ptr + cutlass.Uint32(64)
            jj = jj + cutlass.Int32(8)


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
    """Deterministic cross-warp SMEM reduction & BF16 store for RT=1 (16 N-rows/CTA)."""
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

    # M <= 8 -> total_out = M * 16 <= 128 <= 256 (single pass, no loop!)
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
def _smallm_m8_chunk_mma(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    tg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    """RT=2 (32 N-rows/CTA) Swap-AB MMA with 8-tile (4 jj x 2 tiles) register prefetch ring."""
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))

    b_rem = nbc - wk
    j_valid = cutlass.Int32(0)
    if b_rem > cutlass.Int32(0):
        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

    if j_valid > cutlass.Int32(0):
        gW_base = cutlass.Uint64(W_u8.iterator.toint())
        gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
        n0 = tg * cutlass.Int32(_M8_KROWS)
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
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(3))  # 2 * N * 4 bytes

        xq_ptr = xs_q_base + cutlass.Uint32(g * cutlass.Int32(_M8_RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(g * cutlass.Int32(_M8_CB) + wk)

        ra0 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
        ra1 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
        ra2 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
        ra3 = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
        rws = cute.make_rmem_tensor(cute.make_layout((4, 2)), cutlass.Uint32)
        ra0.fill(0)
        ra1.fill(0)
        ra2.fill(0)
        ra3.fill(0)
        rws.fill(0)

        # Prologue: issue up to 4 jj x 2 tiles = 8 weight tiles back-to-back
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

        w_ptr = w_ptr + cutlass.Uint64(1024)
        sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(2))

        # Steady-state branchless 4-jj (8-tile) ring
        jj = cutlass.Int32(0)
        while jj + cutlass.Int32(8) <= j_valid:
            for u in cutlass.range_constexpr(4):
                b0, b1 = lds64(xq_ptr + cutlass.Uint32(u * 256))
                bs = lds8(xb_ptr + cutlass.Uint32(u * 8))
                wp0 = w_ptr + cutlass.Uint64(u * 256)
                sp0 = sw_ptr + cutlass.Uint64(u) * sw_step_j

                # Tile 0
                a0 = ra0[u, 0]
                a1 = ra1[u, 0]
                a2 = ra2[u, 0]
                a3 = ra3[u, 0]
                s_raw = rws[u, 0]
                v0, v2 = ldg64_nc_noalloc(wp0)
                v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                ra0[u, 0] = v0
                ra1[u, 0] = v1
                ra2[u, 0] = v2
                ra3[u, 0] = v3
                rws[u, 0] = ldg32_nc(sp0)
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                    a0, a1, a2, a3, b0, b1, s_raw >> shift, bs, 0, 0,
                )
                acc[0, 0] = r0
                acc[0, 1] = r1
                acc[0, 2] = r2
                acc[0, 3] = r3

                # Tile 1
                a0 = ra0[u, 1]
                a1 = ra1[u, 1]
                a2 = ra2[u, 1]
                a3 = ra3[u, 1]
                s_raw = rws[u, 1]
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
                    a0, a1, a2, a3, b0, b1, s_raw >> shift, bs, 0, 0,
                )
                acc[1, 0] = r0
                acc[1, 1] = r1
                acc[1, 2] = r2
                acc[1, 3] = r3

            w_ptr = w_ptr + cutlass.Uint64(1024)
            sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(2))
            xq_ptr = xq_ptr + cutlass.Uint32(1024)
            xb_ptr = xb_ptr + cutlass.Uint32(32)
            jj = jj + cutlass.Int32(4)

        # Tail loop (consumes remaining 1..7 jj steps)
        while jj < j_valid:
            for u in cutlass.range_constexpr(4):
                if jj + cutlass.Int32(u) < j_valid:
                    b0, b1 = lds64(xq_ptr + cutlass.Uint32(u * 256))
                    bs = lds8(xb_ptr + cutlass.Uint32(u * 8))
                    wp0 = w_ptr + cutlass.Uint64(u * 256)
                    sp0 = sw_ptr + cutlass.Uint64(u) * sw_step_j

                    a0 = ra0[u, 0]
                    a1 = ra1[u, 0]
                    a2 = ra2[u, 0]
                    a3 = ra3[u, 0]
                    s_raw = rws[u, 0]
                    if jj + cutlass.Int32(4 + u) < j_valid:
                        v0, v2 = ldg64_nc_noalloc(wp0)
                        v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                        ra0[u, 0] = v0
                        ra1[u, 0] = v1
                        ra2[u, 0] = v2
                        ra3[u, 0] = v3
                        rws[u, 0] = ldg32_nc(sp0)
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                        a0, a1, a2, a3, b0, b1, s_raw >> shift, bs, 0, 0,
                    )
                    acc[0, 0] = r0
                    acc[0, 1] = r1
                    acc[0, 2] = r2
                    acc[0, 3] = r3

                    a0 = ra0[u, 1]
                    a1 = ra1[u, 1]
                    a2 = ra2[u, 1]
                    a3 = ra3[u, 1]
                    s_raw = rws[u, 1]
                    if jj + cutlass.Int32(4 + u) < j_valid:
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
                        a0, a1, a2, a3, b0, b1, s_raw >> shift, bs, 0, 0,
                    )
                    acc[1, 0] = r0
                    acc[1, 1] = r1
                    acc[1, 2] = r2
                    acc[1, 3] = r3

            w_ptr = w_ptr + cutlass.Uint64(1024)
            sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(2))
            xq_ptr = xq_ptr + cutlass.Uint32(1024)
            xb_ptr = xb_ptr + cutlass.Uint32(32)
            jj = jj + cutlass.Int32(4)


@cute.jit
def _smallm_m8_reduce_store(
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

    for t in cutlass.range_constexpr(_M8_RT):
        wt = wk * cutlass.Int32(_M8_RT) + cutlass.Int32(t)
        base_c0 = (wt * cutlass.Int32(_M8_MTILE) + col0) * cutlass.Int32(_RED_STRIDE)
        base_c1 = (wt * cutlass.Int32(_M8_MTILE) + col1) * cutlass.Int32(_RED_STRIDE)
        sts_f32(red_base + cutlass.Uint32((base_c0 + g) << cutlass.Int32(2)), acc[t, 0])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g) << cutlass.Int32(2)), acc[t, 1])
        sts_f32(red_base + cutlass.Uint32((base_c0 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[t, 2])
        sts_f32(red_base + cutlass.Uint32((base_c1 + g + cutlass.Int32(8)) << cutlass.Int32(2)), acc[t, 3])
    cute.arch.barrier()

    # M <= 8 -> total_out = M * 32 <= 256 (single pass, no loop!)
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
def _smallm_m16_preload4(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    ra0: cute.Tensor,
    ra1: cute.Tensor,
    ra2: cute.Tensor,
    ra3: cute.Tensor,
    rws: cute.Tensor,
    tg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Issue up to 4 initial weight steps (u=0..3) into ring registers (overlaps with X staging!)."""
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))

    b_rem = nbc - wk
    j_valid = cutlass.Int32(0)
    if b_rem > cutlass.Int32(0):
        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

    gW_base = cutlass.Uint64(W_u8.iterator.toint())
    gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
    n0 = tg * cutlass.Int32(_M64_KROWS)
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

    if j_valid == cutlass.Int32(8):
        for u in cutlass.range_constexpr(4):
            wp = w_ptr + cutlass.Uint64(u * 256)
            v0, v2 = ldg64_nc_noalloc(wp)
            v1, v3 = ldg64_nc_noalloc(wp + w_row8)
            ra0[u] = v0
            ra1[u] = v1
            ra2[u] = v2
            ra3[u] = v3
            rws[u] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)
    elif j_valid > cutlass.Int32(0):
        for u in cutlass.range_constexpr(4):
            if cutlass.Int32(u) < j_valid:
                wp = w_ptr + cutlass.Uint64(u * 256)
                v0, v2 = ldg64_nc_noalloc(wp)
                v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                ra0[u] = v0
                ra1[u] = v1
                ra2[u] = v2
                ra3[u] = v3
                rws[u] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)

    return j_valid, w_ptr, sw_ptr, w_row8, sw_step_j


@cute.jit
def _smallm_m16_consume_preloaded(
    ra0: cute.Tensor,
    ra1: cute.Tensor,
    ra2: cute.Tensor,
    ra3: cute.Tensor,
    rws: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    w_ptr: cutlass.Uint64,
    sw_ptr: cutlass.Uint64,
    w_row8: cutlass.Uint64,
    sw_step_j: cutlass.Uint64,
    j_valid: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Consume preloaded u=0..3 while software-pipelining u=4..7 for m_cur <= 16 (NC=2, CB=64)."""
    if j_valid > cutlass.Int32(0):
        g = lane >> cutlass.Int32(2)
        tig = lane & cutlass.Int32(3)
        shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))
        xq_ptr = xs_q_base + cutlass.Uint32(g * cutlass.Int32(_M64_M16_RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(g * cutlass.Int32(_M64_M16_CB) + wk)

        w_hi = w_ptr + cutlass.Uint64(1024)
        sw_hi = sw_ptr + (sw_step_j << cutlass.Uint64(2))

        if j_valid == cutlass.Int32(8):
            # 100% branchless steady-state + drain over all 8 steps (full CB=64 chunk)
            for u in cutlass.range_constexpr(4):
                a0 = ra0[u]
                a1 = ra1[u]
                a2 = ra2[u]
                a3 = ra3[u]
                ws = rws[u] >> shift

                wp = w_hi + cutlass.Uint64(u * 256)
                v0, v2 = ldg64_nc_noalloc(wp)
                v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                ra0[u] = v0
                ra1[u] = v1
                ra2[u] = v2
                ra3[u] = v3
                rws[u] = ldg32_nc(sw_hi + cutlass.Uint64(u) * sw_step_j)

                for jc in cutlass.range_constexpr(2):
                    b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * _M64_M16_RS + u * 256))
                    bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * _M64_M16_CB + u * 8))
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                        acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                        a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
                    )
                    acc[jc, 0] = r0
                    acc[jc, 1] = r1
                    acc[jc, 2] = r2
                    acc[jc, 3] = r3

            for u in cutlass.range_constexpr(4):
                ws = rws[u] >> shift
                for jc in cutlass.range_constexpr(2):
                    b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * _M64_M16_RS + (u + 4) * 256))
                    bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * _M64_M16_CB + (u + 4) * 8))
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                        acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                        ra0[u], ra1[u], ra2[u], ra3[u], b0, b1, ws, bs, 0, 0,
                    )
                    acc[jc, 0] = r0
                    acc[jc, 1] = r1
                    acc[jc, 2] = r2
                    acc[jc, 3] = r3
        else:
            for u in cutlass.range_constexpr(4):
                if cutlass.Int32(u) < j_valid:
                    a0 = ra0[u]
                    a1 = ra1[u]
                    a2 = ra2[u]
                    a3 = ra3[u]
                    ws = rws[u] >> shift

                    if cutlass.Int32(u + 4) < j_valid:
                        wp = w_hi + cutlass.Uint64(u * 256)
                        v0, v2 = ldg64_nc_noalloc(wp)
                        v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                        ra0[u] = v0
                        ra1[u] = v1
                        ra2[u] = v2
                        ra3[u] = v3
                        rws[u] = ldg32_nc(sw_hi + cutlass.Uint64(u) * sw_step_j)

                    for jc in cutlass.range_constexpr(2):
                        b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * _M64_M16_RS + u * 256))
                        bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * _M64_M16_CB + u * 8))
                        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                            acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                            a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
                        )
                        acc[jc, 0] = r0
                        acc[jc, 1] = r1
                        acc[jc, 2] = r2
                        acc[jc, 3] = r3

            for u in cutlass.range_constexpr(4):
                if cutlass.Int32(u + 4) < j_valid:
                    ws = rws[u] >> shift
                    for jc in cutlass.range_constexpr(2):
                        b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * _M64_M16_RS + (u + 4) * 256))
                        bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * _M64_M16_CB + (u + 4) * 8))
                        r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                            acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                            ra0[u], ra1[u], ra2[u], ra3[u], b0, b1, ws, bs, 0, 0,
                        )
                        acc[jc, 0] = r0
                        acc[jc, 1] = r1
                        acc[jc, 2] = r2
                        acc[jc, 3] = r3


@cute.jit
def _smallm_m16_chunk_mma(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    tg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    """M=9..16 chunk MMA (NC=2, CB=64): preload + consume."""
    ra0 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
    ra0.fill(0)
    ra1.fill(0)
    ra2.fill(0)
    ra3.fill(0)
    rws.fill(0)
    j_valid, w_ptr, sw_ptr, w_row8, sw_step_j = _smallm_m16_preload4(
        W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
        tg, N, K, chunk_b0, nbc, wk, lane,
    )
    _smallm_m16_consume_preloaded(
        ra0, ra1, ra2, ra3, rws, xs_q_base, xs_b_base, acc,
        w_ptr, sw_ptr, w_row8, sw_step_j, j_valid, wk, lane,
    )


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
    """Deterministic cross-warp SMEM reduction & BF16 store for m_cur <= 16 (separate red, single pass)."""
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

    # m_cur <= 16 -> total_out = m_cur * 16 <= 256 (single pass, no loop!)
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
def _smallm_m64_chunk_mma(
    W_u8: cute.Tensor,
    SW_i32: cute.Tensor,
    xs_q_base: cutlass.Uint32,
    xs_b_base: cutlass.Uint32,
    acc: cute.Tensor,
    tg: cutlass.Int32,
    N: cutlass.Int32,
    K: cutlass.Int32,
    chunk_b0: cutlass.Int32,
    nbc: cutlass.Int32,
    wk: cutlass.Int32,
    lane: cutlass.Int32,
):
    """M=17..64 chunk MMA (NC=4, CB=32 -> j_valid <= 4): 2-step software-pipelined ping-pong."""
    g = lane >> cutlass.Int32(2)
    tig = lane & cutlass.Int32(3)
    srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
    shift = cutlass.Uint32((wk & cutlass.Int32(3)) << cutlass.Int32(3))

    b_rem = nbc - wk
    j_valid = cutlass.Int32(0)
    if b_rem > cutlass.Int32(0):
        j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

    if j_valid > cutlass.Int32(0):
        gW_base = cutlass.Uint64(W_u8.iterator.toint())
        gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
        n0 = tg * cutlass.Int32(_M64_KROWS)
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

        xq_ptr = xs_q_base + cutlass.Uint32(g * cutlass.Int32(_M64_RS) + (wk << cutlass.Int32(5)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(g * cutlass.Int32(_M64_CB) + wk)

        if j_valid == cutlass.Int32(4):
            # Branchless 2-step ahead ping-pong (10 weight regs, zero 4-step burst stall!)
            p0_0, p0_2 = ldg64_nc_noalloc(w_ptr)
            p0_1, p0_3 = ldg64_nc_noalloc(w_ptr + w_row8)
            ps0 = ldg32_nc(sw_ptr)

            wp1 = w_ptr + cutlass.Uint64(256)
            p1_0, p1_2 = ldg64_nc_noalloc(wp1)
            p1_1, p1_3 = ldg64_nc_noalloc(wp1 + w_row8)
            ps1 = ldg32_nc(sw_ptr + sw_step_j)

            # u = 0: save p0, prefetch u = 2 into p0 while running jc=0..3
            a0, a1, a2, a3, ws = p0_0, p0_1, p0_2, p0_3, ps0 >> shift
            wp2 = w_ptr + cutlass.Uint64(512)
            p0_0, p0_2 = ldg64_nc_noalloc(wp2)
            p0_1, p0_3 = ldg64_nc_noalloc(wp2 + w_row8)
            ps0 = ldg32_nc(sw_ptr + (sw_step_j << cutlass.Uint64(1)))
            for jc in cutlass.range_constexpr(4):
                b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * _M64_RS))
                bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * _M64_CB))
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                    a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
                )
                acc[jc, 0] = r0
                acc[jc, 1] = r1
                acc[jc, 2] = r2
                acc[jc, 3] = r3

            # u = 1: save p1, prefetch u = 3 into p1 while running jc=0..3
            a0, a1, a2, a3, ws = p1_0, p1_1, p1_2, p1_3, ps1 >> shift
            wp3 = w_ptr + cutlass.Uint64(768)
            p1_0, p1_2 = ldg64_nc_noalloc(wp3)
            p1_1, p1_3 = ldg64_nc_noalloc(wp3 + w_row8)
            ps1 = ldg32_nc(sw_ptr + cutlass.Uint64(3) * sw_step_j)
            for jc in cutlass.range_constexpr(4):
                b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * _M64_RS + 256))
                bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * _M64_CB + 8))
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                    a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
                )
                acc[jc, 0] = r0
                acc[jc, 1] = r1
                acc[jc, 2] = r2
                acc[jc, 3] = r3

            # u = 2: consume p0
            ws = ps0 >> shift
            for jc in cutlass.range_constexpr(4):
                b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * _M64_RS + 512))
                bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * _M64_CB + 16))
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                    p0_0, p0_1, p0_2, p0_3, b0, b1, ws, bs, 0, 0,
                )
                acc[jc, 0] = r0
                acc[jc, 1] = r1
                acc[jc, 2] = r2
                acc[jc, 3] = r3

            # u = 3: consume p1
            ws = ps1 >> shift
            for jc in cutlass.range_constexpr(4):
                b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * _M64_RS + 768))
                bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * _M64_CB + 24))
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                    acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                    p1_0, p1_1, p1_2, p1_3, b0, b1, ws, bs, 0, 0,
                )
                acc[jc, 0] = r0
                acc[jc, 1] = r1
                acc[jc, 2] = r2
                acc[jc, 3] = r3
        else:
            # Partial tail chunk (1 <= j_valid <= 3): 1-step ahead ping-pong
            w0_a0, w0_a2 = ldg64_nc_noalloc(w_ptr)
            w0_a1, w0_a3 = ldg64_nc_noalloc(w_ptr + w_row8)
            ws0 = ldg32_nc(sw_ptr)

            jj = cutlass.Int32(0)
            while jj < j_valid:
                w_ptr = w_ptr + cutlass.Uint64(256)
                sw_ptr = sw_ptr + sw_step_j
                jj_next = jj + cutlass.Int32(1)
                n_a0 = cutlass.Uint32(0)
                n_a1 = cutlass.Uint32(0)
                n_a2 = cutlass.Uint32(0)
                n_a3 = cutlass.Uint32(0)
                n_ws = cutlass.Uint32(0)
                if jj_next < j_valid:
                    n_a0, n_a2 = ldg64_nc_noalloc(w_ptr)
                    n_a1, n_a3 = ldg64_nc_noalloc(w_ptr + w_row8)
                    n_ws = ldg32_nc(sw_ptr)

                ws = ws0 >> shift
                for jc in cutlass.range_constexpr(4):
                    b0, b1 = lds64(xq_ptr + cutlass.Uint32(jc * 8 * _M64_RS))
                    bs = lds8(xb_ptr + cutlass.Uint32(jc * 8 * _M64_CB))
                    r0, r1, r2, r3 = mma_m16n8k32_mxf8_f32(
                        acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                        w0_a0, w0_a1, w0_a2, w0_a3, b0, b1, ws, bs, 0, 0,
                    )
                    acc[jc, 0] = r0
                    acc[jc, 1] = r1
                    acc[jc, 2] = r2
                    acc[jc, 3] = r3

                xq_ptr = xq_ptr + cutlass.Uint32(256)
                xb_ptr = xb_ptr + cutlass.Uint32(8)
                w0_a0 = n_a0
                w0_a1 = n_a1
                w0_a2 = n_a2
                w0_a3 = n_a3
                ws0 = n_ws
                jj = jj_next


@cute.jit
def _smallm_m64_reduce_store(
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
    # red_base aliases xs_q_base: barrier before writing red!
    cute.arch.barrier()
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
# 1. dense_smallm_bf16x_m8_rt1_sm120 (G2 fused, M in 1..8, RT=1 -> 16 N-rows/CTA)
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_RT1_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_RT1_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_RT1_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)

    if nb <= cutlass.Int32(_M8_RT1_CB):
        # Resident path: stage X once per CTA (K <= 5120!)
        _stage_x_bf16(
            X_i64, xs_q_base, xs_b_base, K,
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RT1_RS, _M8_RT1_CB,
        )
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            acc.fill(0.0)
            _smallm_m8_rt1_chunk_mma(
                W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                tg, N, K, cutlass.Int32(0), nb, wk, lane,
            )
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_rt1_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg + gdim
    else:
        # Chunked path for K > 5120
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
                _stage_x_bf16(
                    X_i64, xs_q_base, xs_b_base, K,
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RT1_RS, _M8_RT1_CB,
                )
                _smallm_m8_rt1_chunk_mma(
                    W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                    tg, N, K, chunk_b0, nbc, wk, lane,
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
    _dense_smallm_bf16x_m8_rt1_kernel(
        X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
        M, N, K, has_bias, has_res, act_code, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 2. dense_smallm_prequant_m8_rt1_sm120 (G1 pre-quantized, M in 1..8, RT=1)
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_RT1_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_RT1_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_RT1_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(4)

    if nb <= cutlass.Int32(_M8_RT1_CB):
        _stage_x_prequant(
            X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RT1_RS, _M8_RT1_CB,
        )
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            acc.fill(0.0)
            _smallm_m8_rt1_chunk_mma(
                W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                tg, N, K, cutlass.Int32(0), nb, wk, lane,
            )
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_rt1_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg + gdim
    else:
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
                _stage_x_prequant(
                    X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RT1_RS, _M8_RT1_CB,
                )
                _smallm_m8_rt1_chunk_mma(
                    W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                    tg, N, K, chunk_b0, nbc, wk, lane,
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
    _dense_smallm_prequant_m8_rt1_kernel(
        X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
        M, N, K, m_pad, has_bias, has_res, act_code, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(5)

    if nb <= cutlass.Int32(_M8_CB):
        # Resident path: stage X once per CTA for all tile groups!
        _stage_x_bf16(
            X_i64, xs_q_base, xs_b_base, K,
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RS, _M8_CB,
        )
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4), stride=(4, 1)), cutlass.Float32)
            acc.fill(0.0)
            _smallm_m8_chunk_mma(
                W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                tg, N, K, cutlass.Int32(0), nb, wk, lane,
            )
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg + gdim
    else:
        # Chunked path for K > 4096 (e.g. K=5120, 7680, 9728)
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
                _stage_x_bf16(
                    X_i64, xs_q_base, xs_b_base, K,
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RS, _M8_CB,
                )
                _smallm_m8_chunk_mma(
                    W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                    tg, N, K, chunk_b0, nbc, wk, lane,
                )
                if chunk_b0 + cutlass.Int32(_M8_CB) < nb:
                    cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_CB)
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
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
    _dense_smallm_bf16x_m8_kernel(
        X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
        M, N, K, has_bias, has_res, act_code, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 4. dense_smallm_prequant_m8_sm120 (G1 pre-quantized, M in 1..8, RT=2)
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

    smem = cutlass.utils.SmemAllocator()
    s_buf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_M8_SMEM_BYTES,)), byte_alignment=16)
    xs_q_base = cutlass.Uint32(s_buf.iterator.toint())
    xs_b_base = xs_q_base + cutlass.Uint32(_M8_XQ_BYTES)
    red_base = xs_b_base + cutlass.Uint32(_M8_XB_BYTES)

    wk = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    nb = K >> cutlass.Int32(5)
    ntg = N >> cutlass.Int32(5)

    if nb <= cutlass.Int32(_M8_CB):
        _stage_x_prequant(
            X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
            cutlass.Int32(0), M, cutlass.Int32(0), nb, tidx,
            _M8_RS, _M8_CB,
        )
        tg = bidx
        while tg < ntg:
            acc = cute.make_rmem_tensor(cute.make_layout((_M8_RT, 4), stride=(4, 1)), cutlass.Float32)
            acc.fill(0.0)
            _smallm_m8_chunk_mma(
                W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                tg, N, K, cutlass.Int32(0), nb, wk, lane,
            )
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg + gdim
    else:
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
                _stage_x_prequant(
                    X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                    cutlass.Int32(0), M, chunk_b0, nbc, tidx,
                    _M8_RS, _M8_CB,
                )
                _smallm_m8_chunk_mma(
                    W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                    tg, N, K, chunk_b0, nbc, wk, lane,
                )
                if chunk_b0 + cutlass.Int32(_M8_CB) < nb:
                    cute.arch.barrier()
                chunk_b0 = chunk_b0 + cutlass.Int32(_M8_CB)
            need_bar = cutlass.Int32(0)
            if tg + gdim < ntg:
                need_bar = cutlass.Int32(1)
            _smallm_m8_reduce_store(
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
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
    _dense_smallm_prequant_m8_kernel(
        X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
        M, N, K, m_pad, has_bias, has_res, act_code, pdl,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 5. dense_smallm_bf16x_sm120 (G2 fused, M in 1..64 via grid.y=1..2)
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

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

    if m_cur > cutlass.Int32(0):
        if m_cur <= cutlass.Int32(_M64_M16_MTILE):
            xs_b_m16 = xs_q_base + cutlass.Uint32(_M64_M16_XQ_BYTES)
            red_m16 = xs_b_m16 + cutlass.Uint32(_M64_M16_XB_BYTES)
            if nb <= cutlass.Int32(_M64_M16_CB):
                _stage_x_bf16(
                    X_i64, xs_q_base, xs_b_m16, K,
                    m_base, m_cur, cutlass.Int32(0), nb, tidx,
                    _M64_M16_RS, _M64_M16_CB,
                )
                tg = bidx
                while tg < ntg:
                    acc16 = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                    acc16.fill(0.0)
                    _smallm_m16_chunk_mma(
                        W_u8, SW_i32, xs_q_base, xs_b_m16, acc16,
                        tg, N, K, cutlass.Int32(0), nb, wk, lane,
                    )
                    need_bar = cutlass.Int32(0)
                    if tg + gdim < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m16_reduce_store(
                        acc16, red_m16, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg + gdim
            else:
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
                        ra0 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
                        ra1 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
                        ra2 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
                        ra3 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
                        rws = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
                        ra0.fill(0)
                        ra1.fill(0)
                        ra2.fill(0)
                        ra3.fill(0)
                        rws.fill(0)
                        # Overlap first 4 DRAM weight steps with bf16 X quantization + barrier!
                        j_valid, w_ptr, sw_ptr, w_row8, sw_step_j = _smallm_m16_preload4(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            tg, N, K, chunk_b0, nbc, wk, lane,
                        )
                        _stage_x_bf16(
                            X_i64, xs_q_base, xs_b_m16, K,
                            m_base, m_cur, chunk_b0, nbc, tidx,
                            _M64_M16_RS, _M64_M16_CB,
                        )
                        _smallm_m16_consume_preloaded(
                            ra0, ra1, ra2, ra3, rws, xs_q_base, xs_b_m16, acc16,
                            w_ptr, sw_ptr, w_row8, sw_step_j, j_valid, wk, lane,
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
                    _stage_x_bf16(
                        X_i64, xs_q_base, xs_b_base, K,
                        m_base, m_cur, chunk_b0, nbc, tidx,
                        _M64_RS, _M64_CB,
                    )
                    _smallm_m64_chunk_mma(
                        W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                        tg, N, K, chunk_b0, nbc, wk, lane,
                    )
                    if chunk_b0 + cutlass.Int32(_M64_CB) < nb:
                        cute.arch.barrier()
                    chunk_b0 = chunk_b0 + cutlass.Int32(_M64_CB)
                need_bar = cutlass.Int32(0)
                if tg + gdim < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m64_reduce_store(
                    acc, xs_q_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg + gdim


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
    _dense_smallm_bf16x_kernel(
        X_i64, W_u8, SW_i32, bias_u16, res_u16, D_u16,
        M, N, K, has_bias, has_res, act_code, pdl,
    ).launch(
        grid=[grid_x, grid_y, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        preferred_smem_carveout=100,
    )


# =============================================================================
# 6. dense_smallm_prequant_sm120 (G1 pre-quantized, M in 1..64 via grid.y=1..2)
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
    pdl_prologue(pdl, tidx, cutlass.Int32(1))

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

    if m_cur > cutlass.Int32(0):
        if m_cur <= cutlass.Int32(_M64_M16_MTILE):
            xs_b_m16 = xs_q_base + cutlass.Uint32(_M64_M16_XQ_BYTES)
            red_m16 = xs_b_m16 + cutlass.Uint32(_M64_M16_XB_BYTES)
            if nb <= cutlass.Int32(_M64_M16_CB):
                _stage_x_prequant(
                    X_u8, SX_i32, xs_q_base, xs_b_m16, K, m_pad,
                    m_base, m_cur, cutlass.Int32(0), nb, tidx,
                    _M64_M16_RS, _M64_M16_CB,
                )
                tg = bidx
                while tg < ntg:
                    acc16 = cute.make_rmem_tensor(cute.make_layout((2, 4), stride=(4, 1)), cutlass.Float32)
                    acc16.fill(0.0)
                    _smallm_m16_chunk_mma(
                        W_u8, SW_i32, xs_q_base, xs_b_m16, acc16,
                        tg, N, K, cutlass.Int32(0), nb, wk, lane,
                    )
                    need_bar = cutlass.Int32(0)
                    if tg + gdim < ntg:
                        need_bar = cutlass.Int32(1)
                    _smallm_m16_reduce_store(
                        acc16, red_m16, bias_u16, res_u16, D_u16,
                        tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                    )
                    tg = tg + gdim
            else:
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
                        ra0 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
                        ra1 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
                        ra2 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
                        ra3 = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
                        rws = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Uint32)
                        ra0.fill(0)
                        ra1.fill(0)
                        ra2.fill(0)
                        ra3.fill(0)
                        rws.fill(0)
                        # Overlap first 4 DRAM weight steps with cp.async X staging + barrier!
                        j_valid, w_ptr, sw_ptr, w_row8, sw_step_j = _smallm_m16_preload4(
                            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                            tg, N, K, chunk_b0, nbc, wk, lane,
                        )
                        _stage_x_prequant(
                            X_u8, SX_i32, xs_q_base, xs_b_m16, K, m_pad,
                            m_base, m_cur, chunk_b0, nbc, tidx,
                            _M64_M16_RS, _M64_M16_CB,
                        )
                        _smallm_m16_consume_preloaded(
                            ra0, ra1, ra2, ra3, rws, xs_q_base, xs_b_m16, acc16,
                            w_ptr, sw_ptr, w_row8, sw_step_j, j_valid, wk, lane,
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
                    _stage_x_prequant(
                        X_u8, SX_i32, xs_q_base, xs_b_base, K, m_pad,
                        m_base, m_cur, chunk_b0, nbc, tidx,
                        _M64_RS, _M64_CB,
                    )
                    _smallm_m64_chunk_mma(
                        W_u8, SW_i32, xs_q_base, xs_b_base, acc,
                        tg, N, K, chunk_b0, nbc, wk, lane,
                    )
                    if chunk_b0 + cutlass.Int32(_M64_CB) < nb:
                        cute.arch.barrier()
                    chunk_b0 = chunk_b0 + cutlass.Int32(_M64_CB)
                need_bar = cutlass.Int32(0)
                if tg + gdim < ntg:
                    need_bar = cutlass.Int32(1)
                _smallm_m64_reduce_store(
                    acc, xs_q_base, bias_u16, res_u16, D_u16,
                    tg, m_base, m_cur, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
                )
                tg = tg + gdim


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
    _dense_smallm_prequant_kernel(
        X_u8, SX_i32, W_u8, SW_i32, bias_u16, res_u16, D_u16,
        M, N, K, m_pad, has_bias, has_res, act_code, pdl,
    ).launch(
        grid=[grid_x, grid_y, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
        use_pdl=True,
        preferred_smem_carveout=100,
    )
