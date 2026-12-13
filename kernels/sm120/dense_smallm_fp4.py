"""SM120 Small-M MXFP4 weights with either fused BF16 activation quantization or prequantized MXFP8.

Packed E2M1 checkpoint bytes are expanded only in registers for native block-scaled MMA.
The activation scale is UE8M0 per 32 values.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from kernels.common.epilogue import (
    add_rn_f32,
    apply_dense_epilogue,
    bf16_u16_to_f32,
    ldg32_nc,
    ldg64_nc_noalloc,
    lds8,
    lds64,
    lds_f32,
    sts_f32,
)
from kernels.common.mma_sm120 import f32_to_bf16_u16, mma_m16n8k32_mxf4_mxf8_f32, unpack_fp4x16_ldg64_block
from kernels.common.sync import pdl_prologue_gated
from kernels.sm120.dense_smallm import (
    _smallm_m16_reduce_store,
    _smallm_m32_reduce_store,
    _smallm_m8_rt1_reduce_store,
    _stage_x_bf16,
    _stage_x_prequant,
)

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
#    44288 B <= 49 KiB -> 2 CTAs/SM = 340 slots so N=6144 (192 CTAs) fits in 1 wave!)
_M8_MTILE = 8
_M8_RT = 2
_M8_KROWS = 32
_M8_CB = 128
_M8_RS = _M8_CB * 32 + 32                       # 4128 B
_M8_XQ_BYTES = _M8_MTILE * _M8_RS               # 33024 B
_M8_XB_BYTES = _M8_MTILE * _M8_CB               # 1024 B
_M8_RED_BYTES = _KW * _M8_RT * _M8_MTILE * _RED_STRIDE * 4  # 10240 B
_M8_SMEM_BYTES = _M8_XQ_BYTES + _M8_XB_BYTES + _M8_RED_BYTES  # 44288 B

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

@cute.jit
def _mma_step_nc(
    acc: cute.Tensor,
    w0_lo: cutlass.Uint32,
    w0_hi: cutlass.Uint32,
    w1_lo: cutlass.Uint32,
    w1_hi: cutlass.Uint32,
    ws: cutlass.Uint32,
    xq_u: cutlass.Uint32,
    xb_u: cutlass.Uint32,
    src0: cutlass.Int32,
    src1: cutlass.Int32,
    is_odd: cutlass.Int32,
    NC: int,
    RS: int,
    CB: int,
):
    """Execute 1 (MXFP8) or 2 consecutive (Paired-FP4 LDG.64) K=32 MMA blocks across NC=1/2/4 M-tiles."""
    a0, a2 = unpack_fp4x16_ldg64_block(w0_lo, w0_hi, src0, is_odd)
    a1, a3 = unpack_fp4x16_ldg64_block(w1_lo, w1_hi, src0, is_odd)
    if cutlass.const_expr(NC == 1):
        b0, b1 = lds64(xq_u)
        bs = lds8(xb_u)
        r0, r1, r2, r3 = mma_m16n8k32_mxf4_mxf8_f32(
            acc[0], acc[1], acc[2], acc[3],
            a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
        )
        acc[0] = r0
        acc[1] = r1
        acc[2] = r2
        acc[3] = r3
    else:
        for jc in cutlass.range_constexpr(NC):
            b0, b1 = lds64(xq_u + cutlass.Uint32(jc * 8 * RS))
            bs = lds8(xb_u + cutlass.Uint32(jc * 8 * CB))
            r0, r1, r2, r3 = mma_m16n8k32_mxf4_mxf8_f32(
                acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                a0, a1, a2, a3, b0, b1, ws, bs, 0, 0,
            )
            acc[jc, 0] = r0
            acc[jc, 1] = r1
            acc[jc, 2] = r2
            acc[jc, 3] = r3
    a0, a2 = unpack_fp4x16_ldg64_block(w0_lo, w0_hi, src1, is_odd)
    a1, a3 = unpack_fp4x16_ldg64_block(w1_lo, w1_hi, src1, is_odd)
    if cutlass.const_expr(NC == 1):
        b0, b1 = lds64(xq_u + cutlass.Uint32(32))
        bs = lds8(xb_u + cutlass.Uint32(1))
        r0, r1, r2, r3 = mma_m16n8k32_mxf4_mxf8_f32(
            acc[0], acc[1], acc[2], acc[3],
            a0, a1, a2, a3, b0, b1, ws, bs, 1, 0,
        )
        acc[0] = r0
        acc[1] = r1
        acc[2] = r2
        acc[3] = r3
    else:
        for jc in cutlass.range_constexpr(NC):
            b0, b1 = lds64(xq_u + cutlass.Uint32(jc * 8 * RS + 32))
            bs = lds8(xb_u + cutlass.Uint32(jc * 8 * CB + 1))
            r0, r1, r2, r3 = mma_m16n8k32_mxf4_mxf8_f32(
                acc[jc, 0], acc[jc, 1], acc[jc, 2], acc[jc, 3],
                a0, a1, a2, a3, b0, b1, ws, bs, 1, 0,
            )
            acc[jc, 0] = r0
            acc[jc, 1] = r1
            acc[jc, 2] = r2
            acc[jc, 3] = r3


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
    """Preload up to 8 weight steps of tile group tg (RT=1) into ring registers.

    Each step fetches TWO consecutive K=32 blocks (32B/row = 1 full GDDR7
    sector across 4 lanes via `ldg64_nc_noalloc`) and 1 shared UE8M0 scale word (2x fewer LDGs).
    """
    if tg < ntg:
        if j_valid > cutlass.Int32(0):
            g = lane >> cutlass.Int32(2)
            tig = lane & cutlass.Int32(3)
            srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
            gW_base = cutlass.Uint64(W_u8.iterator.toint())
            gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
            n0 = tg << cutlass.Int32(4)
            k_stride = K >> cutlass.Int32(1)
            w_k_off = (chunk_b0 << cutlass.Int32(4)) + (wk << cutlass.Int32(5))
            sw_k = (chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(1))
            sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(4))
            w_ptr = gW_base + cutlass.Uint64(
                cutlass.Int64(n0 + g) * cutlass.Int64(k_stride)
                + cutlass.Int64(w_k_off)
                + cutlass.Int64(tig << cutlass.Int32(3))
            )
            sw_ptr = gSW_base + cutlass.Uint64(
                (cutlass.Int64(sw_k) * cutlass.Int64(N) + cutlass.Int64(n0 + srow)) << cutlass.Int64(2)
            )
            w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(k_stride))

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
            elif j_valid == cutlass.Int32(4):
                for u in cutlass.range_constexpr(4):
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
        src0 = (lane & cutlass.Int32(~3)) | (tig >> cutlass.Int32(1))
        src1 = src0 | cutlass.Int32(2)
        is_odd = tig & cutlass.Int32(1)

        gW_base = cutlass.Uint64(W_u8.iterator.toint())
        gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
        k_stride = K >> cutlass.Int32(1)
        w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(k_stride))
        shift = cutlass.Uint32((wk & cutlass.Int32(1)) << cutlass.Int32(4))
        w_k_off = (chunk_b0 << cutlass.Int32(4)) + (wk << cutlass.Int32(5))
        sw_k = (chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(1))
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(4))
        xq_step_u = 512
        xb_step_u = 16
        xq_step_8 = 4096
        xb_step_8 = 128
        xq_ptr = xs_q_base + cutlass.Uint32(g * cutlass.Int32(RS) + (wk << cutlass.Int32(6)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(g * cutlass.Int32(CB) + (wk << cutlass.Int32(1)))

        if j_valid == cutlass.Int32(8):
            # Zero-branch fast path: K=2048 (MXFP8) or K=4096 (Paired-FP4) fully preloaded!
            has_next = cutlass.Int32(0)
            w_nxt = cutlass.Uint64(0)
            sw_nxt = cutlass.Uint64(0)
            if cutlass.const_expr(allow_next):
                if tg_next < ntg:
                    has_next = cutlass.Int32(1)
                    n_nxt = tg_next << cutlass.Int32(4)
                    w_nxt = gW_base + cutlass.Uint64(
                        cutlass.Int64(n_nxt + g) * cutlass.Int64(k_stride)
                        + cutlass.Int64(w_k_off)
                        + cutlass.Int64(tig << cutlass.Int32(3))
                    )
                    sw_nxt = gSW_base + cutlass.Uint64(
                        (cutlass.Int64(sw_k) * cutlass.Int64(N) + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                    )
            for u in cutlass.range_constexpr(8):
                w0_lo = ra0[u]
                w1_lo = ra1[u]
                w0_hi = ra2[u]
                w1_hi = ra3[u]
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
                _mma_step_nc(
                    acc, w0_lo, w0_hi, w1_lo, w1_hi, ws,
                    xq_ptr + cutlass.Uint32(u * xq_step_u), xb_ptr + cutlass.Uint32(u * xb_step_u),
                    src0, src1, is_odd, NC, RS, CB,
                )
        elif j_valid == cutlass.Int32(4):
            # Zero-branch K=2048 fast path for Paired-FP4: all 4 pairs (64 blocks) preloaded!
            has_next = cutlass.Int32(0)
            w_nxt = cutlass.Uint64(0)
            sw_nxt = cutlass.Uint64(0)
            if cutlass.const_expr(allow_next):
                if tg_next < ntg:
                    has_next = cutlass.Int32(1)
                    n_nxt = tg_next << cutlass.Int32(4)
                    w_nxt = gW_base + cutlass.Uint64(
                        cutlass.Int64(n_nxt + g) * cutlass.Int64(k_stride)
                        + cutlass.Int64(w_k_off)
                        + cutlass.Int64(tig << cutlass.Int32(3))
                    )
                    sw_nxt = gSW_base + cutlass.Uint64(
                        (cutlass.Int64(sw_k) * cutlass.Int64(N) + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                    )
            for u in cutlass.range_constexpr(4):
                w0_lo = ra0[u]
                w1_lo = ra1[u]
                w0_hi = ra2[u]
                w1_hi = ra3[u]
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
                _mma_step_nc(
                    acc, w0_lo, w0_hi, w1_lo, w1_hi, ws,
                    xq_ptr + cutlass.Uint32(u * xq_step_u), xb_ptr + cutlass.Uint32(u * xb_step_u),
                    src0, src1, is_odd, NC, RS, CB,
                )
        else:
            n0 = tg << cutlass.Int32(4)
            w_ptr = gW_base + cutlass.Uint64(
                cutlass.Int64(n0 + g) * cutlass.Int64(k_stride)
                + cutlass.Int64(w_k_off)
                + cutlass.Int64(tig << cutlass.Int32(3))
                + cutlass.Int64(2048)
            )
            sw_ptr = gSW_base + cutlass.Uint64(
                (cutlass.Int64(sw_k) * cutlass.Int64(N) + cutlass.Int64(n0 + srow)) << cutlass.Int64(2)
            ) + (sw_step_j << cutlass.Uint64(3))

            jj = cutlass.Int32(0)
            while jj + cutlass.Int32(16) <= j_valid:
                for u in cutlass.range_constexpr(8):
                    w0_lo = ra0[u]
                    w1_lo = ra1[u]
                    w0_hi = ra2[u]
                    w1_hi = ra3[u]
                    ws = rws[u] >> shift
                    wp = w_ptr + cutlass.Uint64(u * 256)
                    v0, v2 = ldg64_nc_noalloc(wp)
                    v1, v3 = ldg64_nc_noalloc(wp + w_row8)
                    ra0[u] = v0
                    ra1[u] = v1
                    ra2[u] = v2
                    ra3[u] = v3
                    rws[u] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)
                    _mma_step_nc(
                        acc, w0_lo, w0_hi, w1_lo, w1_hi, ws,
                        xq_ptr + cutlass.Uint32(u * xq_step_u), xb_ptr + cutlass.Uint32(u * xb_step_u),
                        src0, src1, is_odd, NC, RS, CB,
                    )

                w_ptr = w_ptr + cutlass.Uint64(2048)
                sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(3))
                xq_ptr = xq_ptr + cutlass.Uint32(xq_step_8)
                xb_ptr = xb_ptr + cutlass.Uint32(xb_step_8)
                jj = jj + cutlass.Int32(8)

            has_next = cutlass.Int32(0)
            w_nxt = cutlass.Uint64(0)
            sw_nxt = cutlass.Uint64(0)
            if cutlass.const_expr(allow_next):
                if tg_next < ntg:
                    has_next = cutlass.Int32(1)
                    n_nxt = tg_next << cutlass.Int32(4)
                    w_nxt = gW_base + cutlass.Uint64(
                        cutlass.Int64(n_nxt + g) * cutlass.Int64(k_stride)
                        + cutlass.Int64(w_k_off)
                        + cutlass.Int64(tig << cutlass.Int32(3))
                    )
                    sw_nxt = gSW_base + cutlass.Uint64(
                        (cutlass.Int64(sw_k) * cutlass.Int64(N) + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                    )

            while jj < j_valid:
                for u in cutlass.range_constexpr(8):
                    step = jj + cutlass.Int32(u)
                    if step < j_valid:
                        w0_lo = ra0[u]
                        w1_lo = ra1[u]
                        w0_hi = ra2[u]
                        w1_hi = ra3[u]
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
                        _mma_step_nc(
                            acc, w0_lo, w0_hi, w1_lo, w1_hi, ws,
                            xq_ptr + cutlass.Uint32(u * xq_step_u), xb_ptr + cutlass.Uint32(u * xb_step_u),
                            src0, src1, is_odd, NC, RS, CB,
                        )

                w_ptr = w_ptr + cutlass.Uint64(2048)
                sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(3))
                xq_ptr = xq_ptr + cutlass.Uint32(xq_step_8)
                xb_ptr = xb_ptr + cutlass.Uint32(xb_step_8)
                jj = jj + cutlass.Int32(8)


@cute.jit
def _rt2_preload4(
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
    """Preload up to 2 jj x 2 tiles = 4 weight tiles of tile group tg (RT=2) into ring registers."""
    if tg < ntg:
        if j_valid > cutlass.Int32(0):
            g = lane >> cutlass.Int32(2)
            tig = lane & cutlass.Int32(3)
            srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
            gW_base = cutlass.Uint64(W_u8.iterator.toint())
            gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
            n0 = tg << cutlass.Int32(5)
            k_stride = K >> cutlass.Int32(1)
            w_k_off = (chunk_b0 << cutlass.Int32(4)) + (wk << cutlass.Int32(5))
            sw_k = (chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(1))
            sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(4))
            w_ptr = gW_base + cutlass.Uint64(
                cutlass.Int64(n0 + g) * cutlass.Int64(k_stride)
                + cutlass.Int64(w_k_off)
                + cutlass.Int64(tig << cutlass.Int32(3))
            )
            sw_ptr = gSW_base + cutlass.Uint64(
                (cutlass.Int64(sw_k) * cutlass.Int64(N) + cutlass.Int64(n0 + srow)) << cutlass.Int64(2)
            )
            w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(k_stride))
            w_tile16 = cutlass.Uint64(cutlass.Int64(16) * cutlass.Int64(k_stride))

            if j_valid >= cutlass.Int32(2):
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
                wp0 = w_ptr
                sp0 = sw_ptr
                v0, v2 = ldg64_nc_noalloc(wp0)
                v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                ra0[0, 0] = v0
                ra1[0, 0] = v1
                ra2[0, 0] = v2
                ra3[0, 0] = v3
                rws[0, 0] = ldg32_nc(sp0)

                wp1 = wp0 + w_tile16
                v0, v2 = ldg64_nc_noalloc(wp1)
                v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                ra0[0, 1] = v0
                ra1[0, 1] = v1
                ra2[0, 1] = v2
                ra3[0, 1] = v3
                rws[0, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))


@cute.jit
def _mma_rt2_tile(
    acc: cute.Tensor,
    tile_idx: int,
    w0_lo: cutlass.Uint32,
    w0_hi: cutlass.Uint32,
    w1_lo: cutlass.Uint32,
    w1_hi: cutlass.Uint32,
    ws: cutlass.Uint32,
    b0_0: cutlass.Uint32,
    b1_0: cutlass.Uint32,
    bs_0: cutlass.Uint32,
    b0_1: cutlass.Uint32,
    b1_1: cutlass.Uint32,
    bs_1: cutlass.Uint32,
    src0: cutlass.Int32,
    src1: cutlass.Int32,
    is_odd: cutlass.Int32,
):
    a0, a2 = unpack_fp4x16_ldg64_block(w0_lo, w0_hi, src0, is_odd)
    a1, a3 = unpack_fp4x16_ldg64_block(w1_lo, w1_hi, src0, is_odd)
    r0, r1, r2, r3 = mma_m16n8k32_mxf4_mxf8_f32(
        acc[tile_idx, 0], acc[tile_idx, 1], acc[tile_idx, 2], acc[tile_idx, 3],
        a0, a1, a2, a3, b0_0, b1_0, ws, bs_0, 0, 0,
    )
    a0, a2 = unpack_fp4x16_ldg64_block(w0_lo, w0_hi, src1, is_odd)
    a1, a3 = unpack_fp4x16_ldg64_block(w1_lo, w1_hi, src1, is_odd)
    r0, r1, r2, r3 = mma_m16n8k32_mxf4_mxf8_f32(
        r0, r1, r2, r3,
        a0, a1, a2, a3, b0_1, b1_1, ws, bs_1, 1, 0,
    )
    acc[tile_idx, 0] = r0
    acc[tile_idx, 1] = r1
    acc[tile_idx, 2] = r2
    acc[tile_idx, 3] = r3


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
    """Consume preloaded 2x2=4-step ring for RT=2 (NC=1, M<=8) with optional cross-tg prefetch."""
    if j_valid > cutlass.Int32(0):
        g = lane >> cutlass.Int32(2)
        tig = lane & cutlass.Int32(3)
        srow = g + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        src0 = (lane & cutlass.Int32(~3)) | (tig >> cutlass.Int32(1))
        src1 = src0 | cutlass.Int32(2)
        is_odd = tig & cutlass.Int32(1)

        gW_base = cutlass.Uint64(W_u8.iterator.toint())
        gSW_base = cutlass.Uint64(SW_i32.iterator.toint())
        k_stride = K >> cutlass.Int32(1)
        w_row8 = cutlass.Uint64(cutlass.Int64(8) * cutlass.Int64(k_stride))
        w_tile16 = cutlass.Uint64(cutlass.Int64(16) * cutlass.Int64(k_stride))
        shift = cutlass.Uint32((wk & cutlass.Int32(1)) << cutlass.Int32(4))
        w_k_off = (chunk_b0 << cutlass.Int32(4)) + (wk << cutlass.Int32(5))
        sw_k = (chunk_b0 >> cutlass.Int32(2)) + (wk >> cutlass.Int32(1))
        sw_step_j = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(4))
        xq_step_u = 512
        xb_step_u = 16
        xq_step_2 = 1024
        xb_step_2 = 32
        xq_ptr = xs_q_base + cutlass.Uint32(g * cutlass.Int32(RS) + (wk << cutlass.Int32(6)) + (tig << cutlass.Int32(3)))
        xb_ptr = xs_b_base + cutlass.Uint32(g * cutlass.Int32(CB) + (wk << cutlass.Int32(1)))

        n0 = tg << cutlass.Int32(5)
        w_ptr = gW_base + cutlass.Uint64(
            cutlass.Int64(n0 + g) * cutlass.Int64(k_stride)
            + cutlass.Int64(w_k_off)
            + cutlass.Int64(tig << cutlass.Int32(3))
            + cutlass.Int64(512)
        )
        sw_ptr = gSW_base + cutlass.Uint64(
            (cutlass.Int64(sw_k) * cutlass.Int64(N) + cutlass.Int64(n0 + srow)) << cutlass.Int64(2)
        ) + (sw_step_j << cutlass.Uint64(1))

        jj = cutlass.Int32(0)
        while jj + cutlass.Int32(4) <= j_valid:
            for u in cutlass.range_constexpr(2):
                wp0 = w_ptr + cutlass.Uint64(u * 256)
                sp0 = sw_ptr + cutlass.Uint64(u) * sw_step_j
                b0_0, b1_0 = lds64(xq_ptr + cutlass.Uint32(u * xq_step_u))
                bs_0 = lds8(xb_ptr + cutlass.Uint32(u * xb_step_u))
                b0_1 = cutlass.Uint32(0)
                b1_1 = cutlass.Uint32(0)
                bs_1 = cutlass.Uint32(0)
                b0_1, b1_1 = lds64(xq_ptr + cutlass.Uint32(u * xq_step_u + 32))
                bs_1 = lds8(xb_ptr + cutlass.Uint32(u * xb_step_u + 1))

                w0_lo = ra0[u, 0]
                w1_lo = ra1[u, 0]
                w0_hi = ra2[u, 0]
                w1_hi = ra3[u, 0]
                ws = rws[u, 0] >> shift
                v0, v2 = ldg64_nc_noalloc(wp0)
                v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                ra0[u, 0] = v0
                ra1[u, 0] = v1
                ra2[u, 0] = v2
                ra3[u, 0] = v3
                rws[u, 0] = ldg32_nc(sp0)
                _mma_rt2_tile(
                    acc, 0, w0_lo, w0_hi, w1_lo, w1_hi, ws,
                    b0_0, b1_0, bs_0, b0_1, b1_1, bs_1, src0, src1, is_odd,
                )

                w0_lo = ra0[u, 1]
                w1_lo = ra1[u, 1]
                w0_hi = ra2[u, 1]
                w1_hi = ra3[u, 1]
                ws = rws[u, 1] >> shift
                wp1 = wp0 + w_tile16
                v0, v2 = ldg64_nc_noalloc(wp1)
                v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                ra0[u, 1] = v0
                ra1[u, 1] = v1
                ra2[u, 1] = v2
                ra3[u, 1] = v3
                rws[u, 1] = ldg32_nc(sp0 + cutlass.Uint64(64))
                _mma_rt2_tile(
                    acc, 1, w0_lo, w0_hi, w1_lo, w1_hi, ws,
                    b0_0, b1_0, bs_0, b0_1, b1_1, bs_1, src0, src1, is_odd,
                )

            w_ptr = w_ptr + cutlass.Uint64(512)
            sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(1))
            xq_ptr = xq_ptr + cutlass.Uint32(xq_step_2)
            xb_ptr = xb_ptr + cutlass.Uint32(xb_step_2)
            jj = jj + cutlass.Int32(2)

        has_next = cutlass.Int32(0)
        w_nxt = cutlass.Uint64(0)
        sw_nxt = cutlass.Uint64(0)
        if cutlass.const_expr(allow_next):
            if tg_next < ntg:
                has_next = cutlass.Int32(1)
                n_nxt = tg_next << cutlass.Int32(5)
                w_nxt = gW_base + cutlass.Uint64(
                    cutlass.Int64(n_nxt + g) * cutlass.Int64(k_stride)
                    + cutlass.Int64(w_k_off)
                    + cutlass.Int64(tig << cutlass.Int32(3))
                )
                sw_nxt = gSW_base + cutlass.Uint64(
                    (cutlass.Int64(sw_k) * cutlass.Int64(N) + cutlass.Int64(n_nxt + srow)) << cutlass.Int64(2)
                )

        while jj < j_valid:
            for u in cutlass.range_constexpr(2):
                step = jj + cutlass.Int32(u)
                if step < j_valid:
                    b0_0, b1_0 = lds64(xq_ptr + cutlass.Uint32(u * xq_step_u))
                    bs_0 = lds8(xb_ptr + cutlass.Uint32(u * xb_step_u))
                    b0_1 = cutlass.Uint32(0)
                    b1_1 = cutlass.Uint32(0)
                    bs_1 = cutlass.Uint32(0)
                    b0_1, b1_1 = lds64(xq_ptr + cutlass.Uint32(u * xq_step_u + 32))
                    bs_1 = lds8(xb_ptr + cutlass.Uint32(u * xb_step_u + 1))

                    w0_lo = ra0[u, 0]
                    w1_lo = ra1[u, 0]
                    w0_hi = ra2[u, 0]
                    w1_hi = ra3[u, 0]
                    ws = rws[u, 0] >> shift
                    if step + cutlass.Int32(2) < j_valid:
                        wp0 = w_ptr + cutlass.Uint64(u * 256)
                        v0, v2 = ldg64_nc_noalloc(wp0)
                        v1, v3 = ldg64_nc_noalloc(wp0 + w_row8)
                        ra0[u, 0] = v0
                        ra1[u, 0] = v1
                        ra2[u, 0] = v2
                        ra3[u, 0] = v3
                        rws[u, 0] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j)
                    else:
                        if cutlass.const_expr(allow_next):
                            if has_next != cutlass.Int32(0):
                                wp0_n = w_nxt + cutlass.Uint64(u * 256)
                                v0, v2 = ldg64_nc_noalloc(wp0_n)
                                v1, v3 = ldg64_nc_noalloc(wp0_n + w_row8)
                                ra0[u, 0] = v0
                                ra1[u, 0] = v1
                                ra2[u, 0] = v2
                                ra3[u, 0] = v3
                                rws[u, 0] = ldg32_nc(sw_nxt + cutlass.Uint64(u) * sw_step_j)
                    _mma_rt2_tile(
                        acc, 0, w0_lo, w0_hi, w1_lo, w1_hi, ws,
                        b0_0, b1_0, bs_0, b0_1, b1_1, bs_1, src0, src1, is_odd,
                    )

                    w0_lo = ra0[u, 1]
                    w1_lo = ra1[u, 1]
                    w0_hi = ra2[u, 1]
                    w1_hi = ra3[u, 1]
                    ws = rws[u, 1] >> shift
                    if step + cutlass.Int32(2) < j_valid:
                        wp1 = w_ptr + cutlass.Uint64(u * 256) + w_tile16
                        v0, v2 = ldg64_nc_noalloc(wp1)
                        v1, v3 = ldg64_nc_noalloc(wp1 + w_row8)
                        ra0[u, 1] = v0
                        ra1[u, 1] = v1
                        ra2[u, 1] = v2
                        ra3[u, 1] = v3
                        rws[u, 1] = ldg32_nc(sw_ptr + cutlass.Uint64(u) * sw_step_j + cutlass.Uint64(64))
                    else:
                        if cutlass.const_expr(allow_next):
                            if has_next != cutlass.Int32(0):
                                wp1_n = w_nxt + cutlass.Uint64(u * 256) + w_tile16
                                v0, v2 = ldg64_nc_noalloc(wp1_n)
                                v1, v3 = ldg64_nc_noalloc(wp1_n + w_row8)
                                ra0[u, 1] = v0
                                ra1[u, 1] = v1
                                ra2[u, 1] = v2
                                ra3[u, 1] = v3
                                rws[u, 1] = ldg32_nc(sw_nxt + cutlass.Uint64(u) * sw_step_j + cutlass.Uint64(64))
                    _mma_rt2_tile(
                        acc, 1, w0_lo, w0_hi, w1_lo, w1_hi, ws,
                        b0_0, b1_0, bs_0, b0_1, b1_1, bs_1, src0, src1, is_odd,
                    )

            w_ptr = w_ptr + cutlass.Uint64(512)
            sw_ptr = sw_ptr + (sw_step_j << cutlass.Uint64(1))
            xq_ptr = xq_ptr + cutlass.Uint32(xq_step_2)
            xb_ptr = xb_ptr + cutlass.Uint32(xb_step_2)
            jj = jj + cutlass.Int32(2)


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
    ra0.fill(0)
    ra1.fill(0)
    ra2.fill(0)
    ra3.fill(0)
    rws.fill(0)

    if nb <= cutlass.Int32(_M8_RT1_CB):
        b_rem = (nb >> cutlass.Int32(1)) - wk
        j_valid = cutlass.Int32(0)
        if b_rem > cutlass.Int32(0):
            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

        # Pre-PDL: issue all 8 weight steps of first tile group BEFORE waiting & BEFORE X staging!
        _rt1_preload8(
            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
            bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
        )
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
                b_rem = (nbc >> cutlass.Int32(1)) - wk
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
def dense_smallm_bf16x_m8_rt1_sm120_fp4(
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
            min_blocks_per_mp=2,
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
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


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
    ra0.fill(0)
    ra1.fill(0)
    ra2.fill(0)
    ra3.fill(0)
    rws.fill(0)

    if nb <= cutlass.Int32(_M8_RT1_CB):
        b_rem = (nb >> cutlass.Int32(1)) - wk
        j_valid = cutlass.Int32(0)
        if b_rem > cutlass.Int32(0):
            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

        _rt1_preload8(
            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
            bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
        )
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
                b_rem = (nbc >> cutlass.Int32(1)) - wk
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
def dense_smallm_prequant_m8_rt1_sm120_fp4(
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
            min_blocks_per_mp=2,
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
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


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

    ra0 = cute.make_rmem_tensor(cute.make_layout((2, 2)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((2, 2)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((2, 2)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((2, 2)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((2, 2)), cutlass.Uint32)
    ra0.fill(0)
    ra1.fill(0)
    ra2.fill(0)
    ra3.fill(0)
    rws.fill(0)

    if nb <= cutlass.Int32(_M8_CB):
        b_rem = (nb >> cutlass.Int32(1)) - wk
        j_valid = cutlass.Int32(0)
        if b_rem > cutlass.Int32(0):
            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

        _rt2_preload4(
            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
            bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
        )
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
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg_next
    else:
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
                b_rem = (nbc >> cutlass.Int32(1)) - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                _rt2_preload4(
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
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg + gdim


@cute.jit
def dense_smallm_bf16x_m8_sm120_fp4(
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
            min_blocks_per_mp=2,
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
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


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

    ra0 = cute.make_rmem_tensor(cute.make_layout((2, 2)), cutlass.Uint32)
    ra1 = cute.make_rmem_tensor(cute.make_layout((2, 2)), cutlass.Uint32)
    ra2 = cute.make_rmem_tensor(cute.make_layout((2, 2)), cutlass.Uint32)
    ra3 = cute.make_rmem_tensor(cute.make_layout((2, 2)), cutlass.Uint32)
    rws = cute.make_rmem_tensor(cute.make_layout((2, 2)), cutlass.Uint32)
    ra0.fill(0)
    ra1.fill(0)
    ra2.fill(0)
    ra3.fill(0)
    rws.fill(0)

    if nb <= cutlass.Int32(_M8_CB):
        b_rem = (nb >> cutlass.Int32(1)) - wk
        j_valid = cutlass.Int32(0)
        if b_rem > cutlass.Int32(0):
            j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

        _rt2_preload4(
            W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
            bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
        )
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
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg_next
    else:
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
                b_rem = (nbc >> cutlass.Int32(1)) - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)
                _rt2_preload4(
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
                acc, red_base, bias_u16, res_u16, D_u16,
                tg, M, N, has_bias, has_res, act_code, tidx, wk, lane, need_bar,
            )
            tg = tg + gdim


@cute.jit
def dense_smallm_prequant_m8_sm120_fp4(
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
            min_blocks_per_mp=2,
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
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
        )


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
    ra0.fill(0)
    ra1.fill(0)
    ra2.fill(0)
    ra3.fill(0)
    rws.fill(0)

    if m_cur > cutlass.Int32(0):
        if nb <= cutlass.Int32(_M16_RT1_CB):
            b_rem = (nb >> cutlass.Int32(1)) - wk
            j_valid = cutlass.Int32(0)
            if b_rem > cutlass.Int32(0):
                j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

            _rt1_preload8(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
            )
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
                    b_rem = (nbc >> cutlass.Int32(1)) - wk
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
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_bf16x_m16_rt1_sm120_fp4(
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
    ra0.fill(0)
    ra1.fill(0)
    ra2.fill(0)
    ra3.fill(0)
    rws.fill(0)

    if m_cur > cutlass.Int32(0):
        if nb <= cutlass.Int32(_M16_RT1_CB):
            b_rem = (nb >> cutlass.Int32(1)) - wk
            j_valid = cutlass.Int32(0)
            if b_rem > cutlass.Int32(0):
                j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

            _rt1_preload8(
                W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
            )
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
                    b_rem = (nbc >> cutlass.Int32(1)) - wk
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
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_prequant_m16_rt1_sm120_fp4(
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
    ra0.fill(0)
    ra1.fill(0)
    ra2.fill(0)
    ra3.fill(0)
    rws.fill(0)

    if m_cur > cutlass.Int32(0):
        if m_cur <= cutlass.Int32(_M64_M16_MTILE):
            xs_b_m16 = xs_q_base + cutlass.Uint32(_M64_M16_XQ_BYTES)
            red_m16 = xs_b_m16 + cutlass.Uint32(_M64_M16_XB_BYTES)
            if nb <= cutlass.Int32(_M64_M16_CB):
                b_rem = (nb >> cutlass.Int32(1)) - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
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
                        b_rem = (nbc >> cutlass.Int32(1)) - wk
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
                b_rem = (nb >> cutlass.Int32(1)) - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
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
                        b_rem = (nbc >> cutlass.Int32(1)) - wk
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
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_bf16x_sm120_fp4(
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
    ra0.fill(0)
    ra1.fill(0)
    ra2.fill(0)
    ra3.fill(0)
    rws.fill(0)

    if m_cur > cutlass.Int32(0):
        if m_cur <= cutlass.Int32(_M64_M16_MTILE):
            xs_b_m16 = xs_q_base + cutlass.Uint32(_M64_M16_XQ_BYTES)
            red_m16 = xs_b_m16 + cutlass.Uint32(_M64_M16_XB_BYTES)
            if nb <= cutlass.Int32(_M64_M16_CB):
                b_rem = (nb >> cutlass.Int32(1)) - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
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
                        b_rem = (nbc >> cutlass.Int32(1)) - wk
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
                b_rem = (nb >> cutlass.Int32(1)) - wk
                j_valid = cutlass.Int32(0)
                if b_rem > cutlass.Int32(0):
                    j_valid = (b_rem + cutlass.Int32(7)) >> cutlass.Int32(3)

                _rt1_preload8(
                    W_u8, SW_i32, ra0, ra1, ra2, ra3, rws,
                    bidx, ntg, N, K, cutlass.Int32(0), j_valid, wk, lane,
                )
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
                        b_rem = (nbc >> cutlass.Int32(1)) - wk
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
        pdl_prologue_gated(pdl, tidx, cutlass.Int32(1))


@cute.jit
def dense_smallm_prequant_sm120_fp4(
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
