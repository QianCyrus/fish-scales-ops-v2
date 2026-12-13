"""SM120 TMA MXFP8 x MXFP4 grouped GEMMs. FC2 always writes BF16 for ordered reduction.

Packed E2M1 checkpoint bytes are expanded only in registers for native block-scaled MMA.
The activation scale is UE8M0 per 32 values.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import (
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    ldmatrix_x4,
    lds32,
    lds_f32,
    mbarrier_arrive_u32,
    mbarrier_expect_tx_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    named_barrier_sync,
    stg64_u32,
    stg128_u32,
    sts32,
    sts_f32,
)
from kernels.common.mma_sm120 import (
    f32x2_to_bf16x2,
    fp4_ldsm_constants as _fp4_ldsm_constants,
    mma_m16n8k32_mxf8_f32,
    mma_m16n8k32_mxf8_mxf4_f32,
    unpack_ldsm_fp4_n8k32,
)
from kernels.common.quant_math import (
    e8m0_from_amax_ue8m0,
    fabs_f32,
    fmax_f32,
    fp8x4_from_scaled_f32,
    shfl_bfly_f32,
    shfl_idx_u32,
)
from kernels.common.sync import (
    fence_proxy_async_cta,
    pdl_launch_dependents_fence,
    sync_warp,
    pdl_wait_fence,
)
from kernels.sm120.moe_grouped import (
    _MAX_GROUPS,
    _bfind_u32_g,
    _build_tile_prefix,
    _decode_tile_id,
    _l2_evict_first_policy,
    _l2_evict_last_policy,
    _lookup_group_from_m_tile,
    _transpose_2x4_bf16x2_u32,
    _transpose_4x4_bf16x2_u32,
)


@dsl_user_op
def _swiglu_f32(gate: cutlass.Float32, up: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Keep FC1 accumulators in FP32 through SwiGLU, including the amax input to RCEIL."""
    val = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (gate, up)],
        "{\n"
        "  .reg .f32 half_g, t;\n"
        "  mul.rn.f32 half_g, $1, 0f3F000000;\n"
        "  tanh.approx.f32 t, half_g;\n"
        "  add.rn.f32 t, 0f3F800000, t;\n"
        "  mul.rn.f32 t, half_g, t;\n"
        "  mul.rn.f32 $0, t, $2;\n"
        "}",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(val)


@cute.jit
def _store_bf16_row_stg64(
    p0: cutlass.Uint32,
    p1: cutlass.Uint32,
    D_base: cutlass.Uint64,
    row_base: cutlass.Int64,
    r_in: cutlass.Int32,
    rows_valid: cutlass.Int32,
    N: cutlass.Int32,
    col_base: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Transpose 16 bf16 cols across 4 lanes (1 shuffle) and write via 8-byte coalesced STG.64 (32B sector)."""
    o0, o1 = _transpose_2x4_bf16x2_u32(p0, p1, tid)
    if r_in < rows_valid:
        elem_off = (row_base + cutlass.Int64(r_in)) * cutlass.Int64(N) + cutlass.Int64(col_base)
        lane_byte = ((tid & cutlass.Int32(1)) << cutlass.Int32(4)) | ((tid & cutlass.Int32(2)) << cutlass.Int32(2))
        addr = D_base + cutlass.Uint64(elem_off << cutlass.Int64(1)) + cutlass.Uint64(lane_byte)
        stg64_u32(addr, o0, o1)


@cute.jit
def _store_bf16_row_stg128(
    p0: cutlass.Uint32,
    p1: cutlass.Uint32,
    p2: cutlass.Uint32,
    p3: cutlass.Uint32,
    D_base: cutlass.Uint64,
    row_base: cutlass.Int64,
    r_in: cutlass.Int32,
    rows_valid: cutlass.Int32,
    N: cutlass.Int32,
    col_base: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Transpose 32 bf16 cols across 4 lanes and write via 16-byte coalesced STG.128."""
    o0, o1, o2, o3 = _transpose_4x4_bf16x2_u32(p0, p1, p2, p3, tid)
    if r_in < rows_valid:
        elem_off = (row_base + cutlass.Int64(r_in)) * cutlass.Int64(N) + cutlass.Int64(col_base)
        addr = D_base + cutlass.Uint64(elem_off << cutlass.Int64(1)) + cutlass.Uint64(tid << cutlass.Int32(4))
        stg128_u32(addr, o0, o1, o2, o3)


@cute.jit
def _zero_sf_smem_moe(sf_base: cutlass.Uint32, sf_bytes: cutlass.Constexpr[int], tidx: cutlass.Int32, n_threads: cutlass.Constexpr[int]):
    """Zero-initialize SMEM scale staging buffer once at CTA start (guarantees initcheck-clean partial-M reads)."""
    n_words = sf_bytes // 4
    w = tidx
    while w < cutlass.Int32(n_words):
        sts32(sf_base + cutlass.Uint32(w << cutlass.Int32(2)), cutlass.Uint32(0))
        w = w + cutlass.Int32(n_threads)


@dsl_user_op
def _ldg32_nc(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    """32-bit cached non-coherent global load (ld.global.nc.u32) with side-effect ordering."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.u32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@cute.jit
def _load_sa_tail(
    sSF_st: cutlass.Uint32,
    gSA_p: cutlass.Uint64,
    sa_bulk_bytes: cutlass.Uint32,
    sa_tail: cutlass.Int32,
):
    """Copy 1..3 unaligned tail rows of SA_u32 via scalar LDG.NC + STS32 (zero uninit global reads)."""
    if sa_tail > cutlass.Int32(0):
        s_off = sSF_st + sa_bulk_bytes
        g_off = gSA_p + cutlass.Uint64(sa_bulk_bytes)
        sts32(s_off, _ldg32_nc(g_off))
        if sa_tail > cutlass.Int32(1):
            sts32(s_off + cutlass.Uint32(4), _ldg32_nc(g_off + cutlass.Uint64(4)))
            if sa_tail > cutlass.Int32(2):
                sts32(s_off + cutlass.Uint32(8), _ldg32_nc(g_off + cutlass.Uint64(8)))
        fence_proxy_async_cta()


@cute.jit
def _moe_mma_step(
    c0: cutlass.Float32,
    c1: cutlass.Float32,
    c2: cutlass.Float32,
    c3: cutlass.Float32,
    a0: cutlass.Uint32,
    a1: cutlass.Uint32,
    a2: cutlass.Uint32,
    a3: cutlass.Uint32,
    b0: cutlass.Uint32,
    b1: cutlass.Uint32,
    sfa: cutlass.Uint32,
    sfb: cutlass.Uint32,
    byte_sel: cutlass.Constexpr[int],
):
    return mma_m16n8k32_mxf8_mxf4_f32(
        c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, sfb, byte_sel, byte_sel,
    )
    return mma_m16n8k32_mxf8_f32(
        c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, sfb, byte_sel, byte_sel,
    )


@cute.jit
def _load_b2_fp4_n16k32(
    sB_addr: cutlass.Uint32,
    src_lo: cutlass.Int32,
    src_hi: cutlass.Int32,
    sel_pmt: cutlass.Uint32,
):
    """Load 16 N-rows x 32 K-cols of packed FP4 from Swizzle<2,4,3> (BN, 64) SMEM in 1x ldmatrix_x4."""
    w0, w1, _, _ = ldmatrix_x4(sB_addr)
    b0_0, b0_1 = unpack_ldsm_fp4_n8k32(w0, src_lo, src_hi, sel_pmt)
    b1_0, b1_1 = unpack_ldsm_fp4_n8k32(w1, src_lo, src_hi, sel_pmt)
    return b0_0, b0_1, b1_0, b1_1


@cute.jit
def _load_b4_fp4_n32k32(
    sB_addr: cutlass.Uint32,
    src_lo: cutlass.Int32,
    src_hi: cutlass.Int32,
    sel_pmt: cutlass.Uint32,
):
    """Load 32 N-rows x 32 K-cols (4 N-tiles!) of packed FP4 from Swizzle<2,4,3> SMEM in 1x ldmatrix_x4."""
    w0, w1, w2, w3 = ldmatrix_x4(sB_addr)
    b0_0, b0_1 = unpack_ldsm_fp4_n8k32(w0, src_lo, src_hi, sel_pmt)
    b1_0, b1_1 = unpack_ldsm_fp4_n8k32(w1, src_lo, src_hi, sel_pmt)
    b2_0, b2_1 = unpack_ldsm_fp4_n8k32(w2, src_lo, src_hi, sel_pmt)
    b3_0, b3_1 = unpack_ldsm_fp4_n8k32(w3, src_lo, src_hi, sel_pmt)
    return b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1


@cute.jit
def _swiglu_quant_store_row_bn128(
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
    sync_warp()
    amax = fmax_f32(ax_self, partner_ax)
    qs, byte_v, _ = e8m0_from_amax_ue8m0(amax, allow_min_scale=True)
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
def _swiglu_bn128_2mi_epilogue(
    acc: cute.Tensor,
    mi_base: cutlass.Constexpr[int],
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
    sync_after_reads: cutlass.Constexpr[int],
    AMAX_SHIFT: cutlass.Constexpr[int],
    MATH_THREADS: cutlass.Constexpr[int],
):
    """Run SwiGLU + 32-col amax exchange + quantize + store for 2 mi tiles (32 rows/warp, BN=128)."""
    h_buf = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
    ax_buf = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)

    for mi_loc in cutlass.range_constexpr(2):
        mi = mi_base + mi_loc
        r_loc0 = m_w_base + cutlass.Int32(mi * 16) + group
        r_loc1 = r_loc0 + cutlass.Int32(8)

        # Row A (slots 0=gate, 1=up)
        ha0 = _swiglu_f32(acc[mi, 0, 0], acc[mi, 0, 1])
        ha1 = _swiglu_f32(acc[mi, 1, 0], acc[mi, 1, 1])
        ha2 = _swiglu_f32(acc[mi, 2, 0], acc[mi, 2, 1])
        ha3 = _swiglu_f32(acc[mi, 3, 0], acc[mi, 3, 1])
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
        hb0 = _swiglu_f32(acc[mi, 0, 2], acc[mi, 0, 3])
        hb1 = _swiglu_f32(acc[mi, 1, 2], acc[mi, 1, 3])
        hb2 = _swiglu_f32(acc[mi, 2, 2], acc[mi, 2, 3])
        hb3 = _swiglu_f32(acc[mi, 3, 2], acc[mi, 3, 3])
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
            sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(AMAX_SHIFT)) + r_loc0) << cutlass.Int32(2)), ax_a)
            sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(AMAX_SHIFT)) + r_loc1) << cutlass.Int32(2)), ax_b)
        sync_warp()

    # Sync only the math warps; TMA producer warp is never blocked!
    named_barrier_sync(1, MATH_THREADS)
    partner_wn = wn ^ cutlass.Int32(1)
    r_loc_a0 = m_w_base + cutlass.Int32(mi_base * 16) + group
    r_loc_a1 = r_loc_a0 + cutlass.Int32(8)
    r_loc_b0 = r_loc_a0 + cutlass.Int32(16)
    r_loc_b1 = r_loc_b0 + cutlass.Int32(8)
    pax_a0 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(AMAX_SHIFT)) + r_loc_a0) << cutlass.Int32(2)))
    pax_a1 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(AMAX_SHIFT)) + r_loc_a1) << cutlass.Int32(2)))
    pax_b0 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(AMAX_SHIFT)) + r_loc_b0) << cutlass.Int32(2)))
    pax_b1 = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(AMAX_SHIFT)) + r_loc_b1) << cutlass.Int32(2)))
    if cutlass.const_expr(sync_after_reads != 0):
        # Ensure all math warps finish reading s_amax before next persistent tile overwrites it
        named_barrier_sync(1, MATH_THREADS)

    _swiglu_quant_store_row_bn128(
        h_buf[0, 0], h_buf[0, 1], h_buf[0, 2], h_buf[0, 3],
        ax_buf[0], pax_a0, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_a0, rows_valid, n_tile_base, wn, inter, lane, tid,
    )
    _swiglu_quant_store_row_bn128(
        h_buf[1, 0], h_buf[1, 1], h_buf[1, 2], h_buf[1, 3],
        ax_buf[1], pax_a1, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_a1, rows_valid, n_tile_base, wn, inter, lane, tid,
    )
    _swiglu_quant_store_row_bn128(
        h_buf[2, 0], h_buf[2, 1], h_buf[2, 2], h_buf[2, 3],
        ax_buf[2], pax_b0, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_b0, rows_valid, n_tile_base, wn, inter, lane, tid,
    )
    _swiglu_quant_store_row_bn128(
        h_buf[3, 0], h_buf[3, 1], h_buf[3, 2], h_buf[3, 3],
        ax_buf[3], pax_b1, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc_b1, rows_valid, n_tile_base, wn, inter, lane, tid,
    )


@cute.jit
def _swiglu_bn128_1mi_epilogue(
    acc: cute.Tensor,
    s_amax_base: cutlass.Uint32,
    D_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_base: cutlass.Int64,
    sd_base: cutlass.Int64,
    sd_stride: cutlass.Int64,
    m_tile_base: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile_base: cutlass.Int32,
    wn: cutlass.Int32,
    inter: cutlass.Int32,
    lane: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Run SwiGLU + 32-col amax exchange + quantize + store for 1 mi tile (BM=16, BN=128, double-buffered s_amax)."""
    r_loc0 = group
    r_loc1 = group + cutlass.Int32(8)

    ha0 = _swiglu_f32(acc[0, 0, 0], acc[0, 0, 1])
    ha1 = _swiglu_f32(acc[0, 1, 0], acc[0, 1, 1])
    ha2 = _swiglu_f32(acc[0, 2, 0], acc[0, 2, 1])
    ha3 = _swiglu_f32(acc[0, 3, 0], acc[0, 3, 1])
    ax_a = fmax_f32(
        fmax_f32(fabs_f32(ha0), fabs_f32(ha1)),
        fmax_f32(fabs_f32(ha2), fabs_f32(ha3)),
    )
    ax_a = fmax_f32(ax_a, shfl_bfly_f32(ax_a, cutlass.Int32(2)))
    ax_a = fmax_f32(ax_a, shfl_bfly_f32(ax_a, cutlass.Int32(1)))

    hb0 = _swiglu_f32(acc[0, 0, 2], acc[0, 0, 3])
    hb1 = _swiglu_f32(acc[0, 1, 2], acc[0, 1, 3])
    hb2 = _swiglu_f32(acc[0, 2, 2], acc[0, 2, 3])
    hb3 = _swiglu_f32(acc[0, 3, 2], acc[0, 3, 3])
    ax_b = fmax_f32(
        fmax_f32(fabs_f32(hb0), fabs_f32(hb1)),
        fmax_f32(fabs_f32(hb2), fabs_f32(hb3)),
    )
    ax_b = fmax_f32(ax_b, shfl_bfly_f32(ax_b, cutlass.Int32(2)))
    ax_b = fmax_f32(ax_b, shfl_bfly_f32(ax_b, cutlass.Int32(1)))

    if tid == cutlass.Int32(0):
        sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(4)) + r_loc0) << cutlass.Int32(2)), ax_a)
        sts_f32(s_amax_base + cutlass.Uint32(((wn << cutlass.Int32(4)) + r_loc1) << cutlass.Int32(2)), ax_b)

    named_barrier_sync(1, 128)
    partner_wn = wn ^ cutlass.Int32(1)
    pax_a = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(4)) + r_loc0) << cutlass.Int32(2)))
    pax_b = lds_f32(s_amax_base + cutlass.Uint32(((partner_wn << cutlass.Int32(4)) + r_loc1) << cutlass.Int32(2)))

    _swiglu_quant_store_row_bn128(
        ha0, ha1, ha2, ha3, ax_a, pax_a, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc0, rows_valid, n_tile_base, wn, inter, lane, tid,
    )
    _swiglu_quant_store_row_bn128(
        hb0, hb1, hb2, hb3, ax_b, pax_b, D_u32, SD_u8, row_base, sd_base, sd_stride,
        m_tile_base + r_loc1, rows_valid, n_tile_base, wn, inter, lane, tid,
    )


@cute.jit
def _swiglu_bn256_store_row(
    h0: cutlass.Float32, h1: cutlass.Float32, h2: cutlass.Float32, h3: cutlass.Float32,
    h4: cutlass.Float32, h5: cutlass.Float32, h6: cutlass.Float32, h7: cutlass.Float32,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_base: cutlass.Int64,
    sd_base: cutlass.Int64,
    sd_stride: cutlass.Int64,
    r_in: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile: cutlass.Int32,
    wn: cutlass.Int32,
    inter: cutlass.Int32,
    lane: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier in-warp 32-col MXFP8 SwiGLU quantize + store (BN=256)."""
    sync_warp()
    ax_lo = fmax_f32(fmax_f32(fabs_f32(h0), fabs_f32(h1)), fmax_f32(fabs_f32(h2), fabs_f32(h3)))
    ax_hi = fmax_f32(fmax_f32(fabs_f32(h4), fabs_f32(h5)), fmax_f32(fabs_f32(h6), fabs_f32(h7)))
    ax = fmax_f32(ax_lo, ax_hi)
    ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(2)))
    ax = fmax_f32(ax, shfl_bfly_f32(ax, cutlass.Int32(1)))
    qs, byte_v, _ = e8m0_from_amax_ue8m0(ax, allow_min_scale=True)

    q_lo = fp8x4_from_scaled_f32(h0, h1, h2, h3, qs)
    q_hi = fp8x4_from_scaled_f32(h4, h5, h6, h7, qs)

    base_lane = lane & cutlass.Int32(~3)
    sh = cutlass.Uint32(tid << cutlass.Int32(3))
    x0 = shfl_idx_u32(q_lo, base_lane)
    x1 = shfl_idx_u32(q_lo, base_lane + cutlass.Int32(1))
    x2 = shfl_idx_u32(q_lo, base_lane + cutlass.Int32(2))
    x3 = shfl_idx_u32(q_lo, base_lane + cutlass.Int32(3))
    out_w0 = (
        ((x0 >> sh) & cutlass.Uint32(0xFF))
        | (((x1 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
        | (((x2 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
        | (((x3 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
    )
    y0 = shfl_idx_u32(q_hi, base_lane)
    y1 = shfl_idx_u32(q_hi, base_lane + cutlass.Int32(1))
    y2 = shfl_idx_u32(q_hi, base_lane + cutlass.Int32(2))
    y3 = shfl_idx_u32(q_hi, base_lane + cutlass.Int32(3))
    out_w1 = (
        ((y0 >> sh) & cutlass.Uint32(0xFF))
        | (((y1 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(8))
        | (((y2 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(16))
        | (((y3 >> sh) & cutlass.Uint32(0xFF)) << cutlass.Uint32(24))
    )

    if r_in < rows_valid:
        j_base_u32 = (n_tile << cutlass.Int32(5)) + (wn << cutlass.Int32(3))
        dq_row = (row_base + cutlass.Int64(r_in)) * cutlass.Int64(inter >> cutlass.Int32(2)) + cutlass.Int64(j_base_u32)
        DQ_u32[dq_row + cutlass.Int64(tid)] = out_w0
        DQ_u32[dq_row + cutlass.Int64(tid + cutlass.Int32(4))] = out_w1
        if tid == cutlass.Int32(0):
            word_idx = sd_base + cutlass.Int64(n_tile) * sd_stride + cutlass.Int64(r_in)
            SD_u8[(word_idx << cutlass.Int64(2)) + cutlass.Int64(wn)] = cutlass.Uint8(byte_v)


@cute.jit
def _swiglu_bn256_mi2_epilogue(
    acc: cute.Tensor,
    DQ_u32: cute.Tensor,
    SD_u8: cute.Tensor,
    row_base: cutlass.Int64,
    sd_base: cutlass.Int64,
    sd_stride: cutlass.Int64,
    m_tile_base: cutlass.Int32,
    m_w_base: cutlass.Int32,
    rows_valid: cutlass.Int32,
    n_tile: cutlass.Int32,
    wn: cutlass.Int32,
    inter: cutlass.Int32,
    lane: cutlass.Int32,
    group: cutlass.Int32,
    tid: cutlass.Int32,
):
    """Zero-SMEM, zero-barrier SwiGLU+MXFP8 epilogue for BM=64 BN=256 (MI=2, NI=8, 32 INTER cols/warp)."""
    for mi in cutlass.range_constexpr(2):
        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
        r_in1 = r_in0 + cutlass.Int32(8)

        # Row A (slots 0=gate, 1=up)
        ha0 = _swiglu_f32(acc[mi, 0, 0], acc[mi, 0, 1])
        ha1 = _swiglu_f32(acc[mi, 1, 0], acc[mi, 1, 1])
        ha2 = _swiglu_f32(acc[mi, 2, 0], acc[mi, 2, 1])
        ha3 = _swiglu_f32(acc[mi, 3, 0], acc[mi, 3, 1])
        ha4 = _swiglu_f32(acc[mi, 4, 0], acc[mi, 4, 1])
        ha5 = _swiglu_f32(acc[mi, 5, 0], acc[mi, 5, 1])
        ha6 = _swiglu_f32(acc[mi, 6, 0], acc[mi, 6, 1])
        ha7 = _swiglu_f32(acc[mi, 7, 0], acc[mi, 7, 1])
        _swiglu_bn256_store_row(
            ha0, ha1, ha2, ha3, ha4, ha5, ha6, ha7,
            DQ_u32, SD_u8, row_base, sd_base, sd_stride,
            r_in0, rows_valid, n_tile, wn, inter, lane, tid,
        )

        # Row B (slots 2=gate, 3=up)
        hb0 = _swiglu_f32(acc[mi, 0, 2], acc[mi, 0, 3])
        hb1 = _swiglu_f32(acc[mi, 1, 2], acc[mi, 1, 3])
        hb2 = _swiglu_f32(acc[mi, 2, 2], acc[mi, 2, 3])
        hb3 = _swiglu_f32(acc[mi, 3, 2], acc[mi, 3, 3])
        hb4 = _swiglu_f32(acc[mi, 4, 2], acc[mi, 4, 3])
        hb5 = _swiglu_f32(acc[mi, 5, 2], acc[mi, 5, 3])
        hb6 = _swiglu_f32(acc[mi, 6, 2], acc[mi, 6, 3])
        hb7 = _swiglu_f32(acc[mi, 7, 2], acc[mi, 7, 3])
        _swiglu_bn256_store_row(
            hb0, hb1, hb2, hb3, hb4, hb5, hb6, hb7,
            DQ_u32, SD_u8, row_base, sd_base, sd_stride,
            r_in1, rows_valid, n_tile, wn, inter, lane, tid,
        )


@cute.jit
def _mma_row4(
    acc: cute.Tensor,
    mi: cutlass.Constexpr[int],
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
    byte_sel: cutlass.Constexpr[int],
):
    r0, r1, r2, r3 = _moe_mma_step(
        acc[mi, 0, 0], acc[mi, 0, 1], acc[mi, 0, 2], acc[mi, 0, 3],
        a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0, byte_sel,
    )
    acc[mi, 0, 0] = r0
    acc[mi, 0, 1] = r1
    acc[mi, 0, 2] = r2
    acc[mi, 0, 3] = r3

    r0, r1, r2, r3 = _moe_mma_step(
        acc[mi, 1, 0], acc[mi, 1, 1], acc[mi, 1, 2], acc[mi, 1, 3],
        a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1, byte_sel,
    )
    acc[mi, 1, 0] = r0
    acc[mi, 1, 1] = r1
    acc[mi, 1, 2] = r2
    acc[mi, 1, 3] = r3

    r0, r1, r2, r3 = _moe_mma_step(
        acc[mi, 2, 0], acc[mi, 2, 1], acc[mi, 2, 2], acc[mi, 2, 3],
        a0, a1, a2, a3, b2_0, b2_1, sfa, sfb2, byte_sel,
    )
    acc[mi, 2, 0] = r0
    acc[mi, 2, 1] = r1
    acc[mi, 2, 2] = r2
    acc[mi, 2, 3] = r3

    r0, r1, r2, r3 = _moe_mma_step(
        acc[mi, 3, 0], acc[mi, 3, 1], acc[mi, 3, 2], acc[mi, 3, 3],
        a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3, byte_sel,
    )
    acc[mi, 3, 0] = r0
    acc[mi, 3, 1] = r1
    acc[mi, 3, 2] = r2
    acc[mi, 3, 3] = r3


@cute.jit
def _prefill_compute_bk128_regs(
    sA_stage: cutlass.Uint32,
    sB_stage: cutlass.Uint32,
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
    mbar_empty_u32: cutlass.Uint32,
    src_lo: cutlass.Int32,
    src_hi: cutlass.Int32,
    sel_pmt: cutlass.Uint32,
):
    """Execute 64 consecutive QMMA.SF.16832 (4 k32 x 4 mi x 4 ni) with register-resident scales."""
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_off0 + cutlass.Uint32(2048))
    b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1 = _load_b4_fp4_n32k32(
        sB_stage + ldB_off0, src_lo, src_hi, sel_pmt,
    )
    for k32 in cutlass.range_constexpr(3):
        xor_cur = k32 * 32
        xor_nxt = (k32 + 1) * 32
        ldA_cur = ldA_off0 ^ cutlass.Uint32(xor_cur)
        ldA_nxt = ldA_off0 ^ cutlass.Uint32(xor_nxt)
        ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 16)
        _mma_row4(
            acc, 0, a0_0, a0_1, a0_2, a0_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa0, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_cur + cutlass.Uint32(4096))
        _mma_row4(
            acc, 1, a1_0, a1_1, a1_2, a1_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa1, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_cur + cutlass.Uint32(6144))
        _mma_row4(
            acc, 2, a0_0, a0_1, a0_2, a0_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa2, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_nxt)
        bw0, bw1, bw2, bw3 = ldmatrix_x4(sB_stage + ldB_nxt)
        _mma_row4(
            acc, 3, a1_0, a1_1, a1_2, a1_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa3, sfb0, sfb1, sfb2, sfb3, k32,
        )
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_nxt + cutlass.Uint32(2048))
        b0_0, b0_1 = unpack_ldsm_fp4_n8k32(bw0, src_lo, src_hi, sel_pmt)
        b1_0, b1_1 = unpack_ldsm_fp4_n8k32(bw1, src_lo, src_hi, sel_pmt)
        b2_0, b2_1 = unpack_ldsm_fp4_n8k32(bw2, src_lo, src_hi, sel_pmt)
        b3_0, b3_1 = unpack_ldsm_fp4_n8k32(bw3, src_lo, src_hi, sel_pmt)
    ldA_3 = ldA_off0 ^ cutlass.Uint32(96)
    _mma_row4(
        acc, 0, a0_0, a0_1, a0_2, a0_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa0, sfb0, sfb1, sfb2, sfb3, 3,
    )
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_3 + cutlass.Uint32(4096))
    _mma_row4(
        acc, 1, a1_0, a1_1, a1_2, a1_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa1, sfb0, sfb1, sfb2, sfb3, 3,
    )
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_3 + cutlass.Uint32(6144))
    fence_proxy_async_cta()
    mbarrier_arrive_u32(mbar_empty_u32)
    _mma_row4(
        acc, 2, a0_0, a0_1, a0_2, a0_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa2, sfb0, sfb1, sfb2, sfb3, 3,
    )
    _mma_row4(
        acc, 3, a1_0, a1_1, a1_2, a1_3,
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
        sfa3, sfb0, sfb1, sfb2, sfb3, 3,
    )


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
    src_lo: cutlass.Int32,
    src_hi: cutlass.Int32,
    sel_pmt: cutlass.Uint32,
):
    """Execute 64 consecutive QMMA.SF.16832 (4 k32 x 4 mi x 4 ni) with SMEM TMA scales."""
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
    _prefill_compute_bk128_regs(
        sA_stage, sB_stage, ldA_off0, ldB_off0,
        sfa0, sfa1, sfa2, sfa3, sfb0, sfb1, sfb2, sfb3,
        acc, mbar_empty_u32, src_lo, src_hi, sel_pmt,
    )


@cute.jit
def _dispatch_prefill_stage(
    stage: cutlass.Int32,
    tma_a: cute.CopyAtom,
    tma_b: cute.CopyAtom,
    sA: cute.Tensor,
    sB: cute.Tensor,
    gA_tile: cute.Tensor,
    gB_tile: cute.Tensor,
    sSF_base: cutlass.Uint32,
    gSA_p: cutlass.Uint64,
    gSB_p: cutlass.Uint64,
    sa_bytes: cutlass.Uint32,
    sa_tail: cutlass.Int32,
    tx_bytes: cutlass.Uint32,
    mbar_full0_u32: cutlass.Uint32,
    mbar_empty0_u32: cutlass.Uint32,
    s_mbar: cute.Tensor,
    empty_parity: cutlass.Int32,
    cp_a: cutlass.Int64,
    cp_b: cutlass.Int64,
    use_ef_b: cutlass.Int32,
    STAGES: cutlass.Constexpr[int],
):
    for st in cutlass.range_constexpr(STAGES):
        if stage == cutlass.Int32(st):
            sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
            sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
            _issue_prefill_full_stage(
                tma_a, tma_b, sA_st, sB_st, gA_tile, gB_tile,
                sSF_base + cutlass.Uint32(st * 1024),
                gSA_p, gSB_p, sa_bytes, sa_tail, tx_bytes,
                mbar_full0_u32 + cutlass.Uint32(st * 8),
                mbar_empty0_u32 + cutlass.Uint32(st * 8),
                s_mbar.iterator + st, empty_parity, cp_a, cp_b, use_ef_b,
            )


@cute.jit
def _issue_prefill_full_stage(
    tma_a: cute.CopyAtom,
    tma_b: cute.CopyAtom,
    sA_st: cute.Tensor,
    sB_st: cute.Tensor,
    gA_tile: cute.Tensor,
    gB_tile: cute.Tensor,
    sSF_st_u32: cutlass.Uint32,
    gSA_p: cutlass.Uint64,
    gSB_p: cutlass.Uint64,
    sa_bytes: cutlass.Uint32,
    sa_tail: cutlass.Int32,
    tx_bytes: cutlass.Uint32,
    mbar_full_u32: cutlass.Uint32,
    mbar_empty_u32: cutlass.Uint32,
    mbar_full_ptr,
    empty_parity: cutlass.Int32,
    cp_a: cutlass.Int64,
    cp_b: cutlass.Int64,
    use_ef_b: cutlass.Int32,
):
    """Single-lane TMA producer stage issue (wait empty, expect_tx, SA/SB 1D TMA + scalar tail, A/B 2D/3D TMA)."""
    mbarrier_wait_u32(mbar_empty_u32, empty_parity)
    tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA_st, gA_tile)
    tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB_st, gB_tile)
    mbarrier_expect_tx_u32(mbar_full_u32, tx_bytes)
    if sa_bytes != cutlass.Uint32(0):
        cp_async_bulk_1d(sSF_st_u32, gSA_p, sa_bytes, mbar_full_u32)
    cp_async_bulk_1d(sSF_st_u32 + cutlass.Uint32(512), gSB_p, cutlass.Uint32(512), mbar_full_u32)
    cute.copy(tma_a, tAgA, tAsA, tma_bar_ptr=mbar_full_ptr, cache_policy=cp_a)
    if use_ef_b != cutlass.Int32(0):
        cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=mbar_full_ptr, cache_policy=cp_b)
    else:
        cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=mbar_full_ptr)
    _load_sa_tail(sSF_st_u32, gSA_p, sa_bytes, sa_tail)
    mbarrier_arrive_u32(mbar_full_u32)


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
    STAGES = 3
    B_COLS = 64
    SB_STAGE_BYTES = 128 * B_COLS
    FIXED_TX_BYTES = 16384 + SB_STAGE_BYTES + 512

    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_tile_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    sSF = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((STAGES * 1024,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2 * STAGES,)), byte_alignment=8)
    s_amax_base = cutlass.Uint32(0)
    if cutlass.const_expr(EPI == 1):
        s_amax = smem.allocate_tensor(cutlass.Float32, cute.make_layout((512,)), byte_alignment=16)
        s_amax_base = cutlass.Uint32(s_amax.iterator.toint())

    sA_base = cutlass.Uint32(sA.iterator.toint())
    sB_base = cutlass.Uint32(sB.iterator.toint())
    sSF_base = cutlass.Uint32(sSF.iterator.toint())
    mbar_full0_u32 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_full1_u32 = mbar_full0_u32 + cutlass.Uint32(8)
    mbar_empty0_u32 = mbar_full0_u32 + cutlass.Uint32(STAGES * 8)
    mbar_empty1_u32 = mbar_empty0_u32 + cutlass.Uint32(8)

    # Pre-PDL-wait prologue: zero sSF (initcheck-clean partial-M), descriptor prefetch,
    # mbarrier init, and prefix scan over grandparent-or-older masked_m (single CTA barrier for G <= 128!).
    _zero_sf_smem_moe(sSF_base, STAGES * 1024, tidx, 288)
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_init_u32(mbar_full0_u32 + cutlass.Uint32(st * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_empty0_u32 + cutlass.Uint32(st * 8), cutlass.Int32(256))
        fence_mbarrier_init_release()

    max_rows = m_cap
    if cutlass.const_expr(COMPACT == 1):
        max_rows = act_rows

    if pdl == cutlass.Int32(1):
        pdl_wait_fence()

    _build_tile_prefix(s_tile_off, masked_m, num_groups, max_rows, perm_stride, tidx, 288, 7, 127)

    total_m_tiles = s_tile_off[num_groups]
    num_n_tiles = N >> cutlass.Int32(7)
    total_tiles = total_m_tiles * num_n_tiles
    if total_tiles > cutlass.Int32(0):
        nt_u = cutlass.Uint32(num_n_tiles)
        nt_mask = nt_u - cutlass.Uint32(1)
        nt_pow2 = cutlass.Int32(0)
        if (nt_u & nt_mask) == cutlass.Uint32(0):
            nt_pow2 = cutlass.Int32(1)
        nt_shift = _bfind_u32_g(nt_u)
        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        num_kp = K >> cutlass.Int32(7)

        if warp_id == cutlass.Int32(8):
            # --- Producer Warp (Warp 8): single-lane TMA A/B + 1D TMA SA/SB, pre-wait B/SFB prefetch ---
            if lane == cutlass.Int32(0):
                sA_0 = cute.group_modes(cute.slice_(sA, (None, None, 0)), 0, 2)
                sA_1 = cute.group_modes(cute.slice_(sA, (None, None, 1)), 0, 2)
                sB_0 = cute.group_modes(cute.slice_(sB, (None, None, 0)), 0, 2)
                sB_1 = cute.group_modes(cute.slice_(sB, (None, None, 1)), 0, 2)

                gSA_base = cutlass.Uint64(SA_u32.iterator.toint())
                gSW_base = cutlass.Uint64(SW_u32.iterator.toint())
                gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))
                cp_a = _l2_evict_last_policy()
                cp_b = _l2_evict_first_policy()

                g0 = cutlass.Int32(0)
                n_tile0 = cutlass.Int32(0)
                m_tma_tile0 = cutlass.Int32(0)
                sa_bytes0 = cutlass.Uint32(0)
                sa_tail0 = cutlass.Int32(0)
                tx_bytes0 = cutlass.Uint32(0)
                gSA_p0 = cutlass.Uint64(0)
                gSA_step0 = cutlass.Uint64(0)
                gSB_p0 = cutlass.Uint64(0)
                ef_b0 = cutlass.Int32(0)

                if bidx < total_tiles:
                    m_glob0, n_tile0 = _decode_tile_id(bidx, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                    g0, m_tile_in_g0 = _lookup_group_from_m_tile(s_tile_off, m_glob0, num_groups, perm_stride)
                    mm0 = masked_m[g0]
                    if mm0 <= cutlass.Int32(192):
                        ef_b0 = cutlass.Int32(1)
                    m_tile_base0 = m_tile_in_g0 << cutlass.Int32(7)
                    n_tile_base0 = n_tile0 << cutlass.Int32(7)
                    m_tma_tile0 = m_tile_in_g0
                    rows_valid0 = cutlass.Int32(0)
                    if cutlass.const_expr(COMPACT == 1):
                        b0_0 = blk0[g0]
                        m_tma_tile0 = b0_0 + m_tile_in_g0
                        row_base0_i32 = b0_0 << cutlass.Int32(7)
                        rows_valid0 = min_i32(mm0, act_rows - row_base0_i32)
                        gSA_p0 = gSA_base + cutlass.Uint64((cutlass.Int64(row_base0_i32) + cutlass.Int64(m_tile_base0)) << cutlass.Int64(2))
                        gSA_step0 = cutlass.Uint64(cutlass.Int64(act_rows) << cutlass.Int64(2))
                    else:
                        rows_valid0 = min_i32(mm0, m_cap)
                        sa_g_off0 = cutlass.Int64(g0) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap) + cutlass.Int64(m_tile_base0)
                        gSA_p0 = gSA_base + cutlass.Uint64(sa_g_off0 << cutlass.Int64(2))
                        gSA_step0 = cutlass.Uint64(cutlass.Int64(m_cap) << cutlass.Int64(2))
                    sa_rows0 = min_i32(cutlass.Int32(128), rows_valid0 - m_tile_base0)
                    if sa_rows0 < cutlass.Int32(0):
                        sa_rows0 = cutlass.Int32(0)
                    sa_bulk_rows0 = sa_rows0 & cutlass.Int32(~3)
                    sa_tail0 = sa_rows0 & cutlass.Int32(3)
                    sa_bytes0 = cutlass.Uint32(sa_bulk_rows0 << cutlass.Int32(2))
                    tx_bytes0 = cutlass.Uint32(FIXED_TX_BYTES) + sa_bytes0
                    sw_g_off0 = cutlass.Int64(g0) * cutlass.Int64(num_kp) * cutlass.Int64(N) + cutlass.Int64(n_tile_base0)
                    gSB_p0 = gSW_base + cutlass.Uint64(sw_g_off0 << cutlass.Int64(2))

                    # Pre-PDL-wait static weight prefetch (B + SFB) for tile 0 stages 0..STAGES-1
                    for st in cutlass.range_constexpr(STAGES):
                        if cutlass.Int32(st) < num_kp:
                            sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
                            gB_pre = cute.group_modes(
                                cute.slice_(cute.local_tile(mB_tma, (128, B_COLS, 1), (n_tile0, cutlass.Int32(st), g0)), (None, None, 0)),
                                0, 2,
                            )
                            tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB_st, gB_pre)
                            mbar_f_st = mbar_full0_u32 + cutlass.Uint32(st * 8)
                            mbarrier_expect_tx_u32(mbar_f_st, tx_bytes0)
                            cp_async_bulk_1d(sSF_base + cutlass.Uint32(st * 1024 + 512), gSB_p0, cutlass.Uint32(512), mbar_f_st)
                            if ef_b0 != cutlass.Int32(0):
                                cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_b)
                            else:
                                cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=s_mbar.iterator + st)
                            gSB_p0 = gSB_p0 + gSB_step

                if pdl == cutlass.Int32(2):
                    pdl_wait_fence()

                stage = cutlass.Int32(0)
                empty_parity = cutlass.Int32(1)
                if bidx < total_tiles:
                    # Finish tile 0 activation loads (A + SFA) for pre-waited stages 0..STAGES-1
                    for st in cutlass.range_constexpr(STAGES):
                        if cutlass.Int32(st) < num_kp:
                            sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
                            if cutlass.const_expr(COMPACT == 1):
                                gA_pre = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile0, cutlass.Int32(st))), 0, 2)
                            else:
                                gA_pre = cute.group_modes(
                                    cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile0, cutlass.Int32(st), g0)), (None, None, 0)),
                                    0, 2,
                                )
                            tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA_st, gA_pre)
                            mbar_f_st = mbar_full0_u32 + cutlass.Uint32(st * 8)
                            sSF_st = sSF_base + cutlass.Uint32(st * 1024)
                            if sa_bytes0 != cutlass.Uint32(0):
                                cp_async_bulk_1d(sSF_st, gSA_p0, sa_bytes0, mbar_f_st)
                            cute.copy(tma_a, tAgA, tAsA, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_a)
                            _load_sa_tail(sSF_st, gSA_p0, sa_bytes0, sa_tail0)
                            mbarrier_arrive_u32(mbar_f_st)
                            gSA_p0 = gSA_p0 + gSA_step0
                            stage = stage + cutlass.Int32(1)
                            if stage == cutlass.Int32(STAGES):
                                stage = cutlass.Int32(0)
                                empty_parity = empty_parity ^ cutlass.Int32(1)

                    # Finish remaining kp = STAGES..num_kp-1 of tile 0
                    kp0 = cutlass.Int32(STAGES)
                    if cutlass.const_expr(STAGES == 2):
                        if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                            while kp0 < num_kp:
                                if cutlass.const_expr(COMPACT == 1):
                                    gA_e0 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile0, kp0)), 0, 2)
                                    gA_e1 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile0, kp0 + cutlass.Int32(1))), 0, 2)
                                else:
                                    gA_e0 = cute.group_modes(
                                        cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile0, kp0, g0)), (None, None, 0)),
                                        0, 2,
                                    )
                                    gA_e1 = cute.group_modes(
                                        cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile0, kp0 + cutlass.Int32(1), g0)), (None, None, 0)),
                                        0, 2,
                                    )
                                gB_e0 = cute.group_modes(
                                    cute.slice_(cute.local_tile(mB_tma, (128, B_COLS, 1), (n_tile0, kp0, g0)), (None, None, 0)),
                                    0, 2,
                                )
                                gB_e1 = cute.group_modes(
                                    cute.slice_(cute.local_tile(mB_tma, (128, B_COLS, 1), (n_tile0, kp0 + cutlass.Int32(1), g0)), (None, None, 0)),
                                    0, 2,
                                )
                                _issue_prefill_full_stage(
                                    tma_a, tma_b, sA_0, sB_0, gA_e0, gB_e0,
                                    sSF_base, gSA_p0, gSB_p0, sa_bytes0, sa_tail0, tx_bytes0,
                                    mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity, cp_a, cp_b, ef_b0,
                                )
                                gSA_p0 = gSA_p0 + gSA_step0
                                gSB_p0 = gSB_p0 + gSB_step
                                _issue_prefill_full_stage(
                                    tma_a, tma_b, sA_1, sB_1, gA_e1, gB_e1,
                                    sSF_base + cutlass.Uint32(1024), gSA_p0, gSB_p0, sa_bytes0, sa_tail0, tx_bytes0,
                                    mbar_full1_u32, mbar_empty1_u32, s_mbar.iterator + 1, empty_parity, cp_a, cp_b, ef_b0,
                                )
                                gSA_p0 = gSA_p0 + gSA_step0
                                gSB_p0 = gSB_p0 + gSB_step
                                empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp0 = kp0 + cutlass.Int32(2)
                        else:
                            while kp0 < num_kp:
                                if cutlass.const_expr(COMPACT == 1):
                                    gA_t0 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile0, kp0)), 0, 2)
                                else:
                                    gA_t0 = cute.group_modes(
                                        cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile0, kp0, g0)), (None, None, 0)),
                                        0, 2,
                                    )
                                gB_t0 = cute.group_modes(
                                    cute.slice_(cute.local_tile(mB_tma, (128, B_COLS, 1), (n_tile0, kp0, g0)), (None, None, 0)),
                                    0, 2,
                                )
                                if stage == cutlass.Int32(0):
                                    _issue_prefill_full_stage(
                                        tma_a, tma_b, sA_0, sB_0, gA_t0, gB_t0,
                                        sSF_base, gSA_p0, gSB_p0, sa_bytes0, sa_tail0, tx_bytes0,
                                        mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity, cp_a, cp_b, ef_b0,
                                    )
                                else:
                                    _issue_prefill_full_stage(
                                        tma_a, tma_b, sA_1, sB_1, gA_t0, gB_t0,
                                        sSF_base + cutlass.Uint32(1024), gSA_p0, gSB_p0, sa_bytes0, sa_tail0, tx_bytes0,
                                        mbar_full1_u32, mbar_empty1_u32, s_mbar.iterator + 1, empty_parity, cp_a, cp_b, ef_b0,
                                    )
                                gSA_p0 = gSA_p0 + gSA_step0
                                gSB_p0 = gSB_p0 + gSB_step
                                stage = stage ^ cutlass.Int32(1)
                                if stage == cutlass.Int32(0):
                                    empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp0 = kp0 + cutlass.Int32(1)
                    else:
                        while kp0 < num_kp:
                            if cutlass.const_expr(COMPACT == 1):
                                gA_t0 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile0, kp0)), 0, 2)
                            else:
                                gA_t0 = cute.group_modes(
                                    cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile0, kp0, g0)), (None, None, 0)),
                                    0, 2,
                                )
                            gB_t0 = cute.group_modes(
                                cute.slice_(cute.local_tile(mB_tma, (128, B_COLS, 1), (n_tile0, kp0, g0)), (None, None, 0)),
                                0, 2,
                            )
                            _dispatch_prefill_stage(
                                stage, tma_a, tma_b, sA, sB, gA_t0, gB_t0,
                                sSF_base, gSA_p0, gSB_p0, sa_bytes0, sa_tail0, tx_bytes0,
                                mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity, cp_a, cp_b, ef_b0, STAGES,
                            )
                            gSA_p0 = gSA_p0 + gSA_step0
                            gSB_p0 = gSB_p0 + gSB_step
                            stage = stage + cutlass.Int32(1)
                            if stage == cutlass.Int32(STAGES):
                                stage = cutlass.Int32(0)
                                empty_parity = empty_parity ^ cutlass.Int32(1)
                            kp0 = kp0 + cutlass.Int32(1)

                    # Subsequent persistent tiles in continuous cross-tile TMA ring
                    tile_id = bidx + gdim
                    while tile_id < total_tiles:
                        m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                        g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                        mm = masked_m[g]
                        ef_b = cutlass.Int32(0)
                        if mm <= cutlass.Int32(192):
                            ef_b = cutlass.Int32(1)
                        m_tile_base = m_tile_in_g << cutlass.Int32(7)
                        n_tile_base = n_tile << cutlass.Int32(7)

                        m_tma_tile = m_tile_in_g
                        rows_valid_g = cutlass.Int32(0)
                        gSA_p = cutlass.Uint64(0)
                        gSA_step = cutlass.Uint64(0)
                        if cutlass.const_expr(COMPACT == 1):
                            b0 = blk0[g]
                            m_tma_tile = b0 + m_tile_in_g
                            row_base_i32 = b0 << cutlass.Int32(7)
                            rows_valid_g = min_i32(mm, act_rows - row_base_i32)
                            gSA_p = gSA_base + cutlass.Uint64((cutlass.Int64(row_base_i32) + cutlass.Int64(m_tile_base)) << cutlass.Int64(2))
                            gSA_step = cutlass.Uint64(cutlass.Int64(act_rows) << cutlass.Int64(2))
                        else:
                            rows_valid_g = min_i32(mm, m_cap)
                            sa_g_off = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap) + cutlass.Int64(m_tile_base)
                            gSA_p = gSA_base + cutlass.Uint64(sa_g_off << cutlass.Int64(2))
                            gSA_step = cutlass.Uint64(cutlass.Int64(m_cap) << cutlass.Int64(2))

                        sa_rows = min_i32(cutlass.Int32(128), rows_valid_g - m_tile_base)
                        if sa_rows < cutlass.Int32(0):
                            sa_rows = cutlass.Int32(0)
                        sa_bulk_rows = sa_rows & cutlass.Int32(~3)
                        sa_tail = sa_rows & cutlass.Int32(3)
                        sa_bytes = cutlass.Uint32(sa_bulk_rows << cutlass.Int32(2))
                        tx_bytes = cutlass.Uint32(FIXED_TX_BYTES) + sa_bytes
                        sw_g_off = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
                        gSB_p = gSW_base + cutlass.Uint64(sw_g_off << cutlass.Int64(2))

                        kp = cutlass.Int32(0)
                        if cutlass.const_expr(STAGES == 2):
                            if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                                while kp < num_kp:
                                    if cutlass.const_expr(COMPACT == 1):
                                        gA_k0 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile, kp)), 0, 2)
                                        gA_k1 = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile, kp + cutlass.Int32(1))), 0, 2)
                                    else:
                                        gA_k0 = cute.group_modes(
                                            cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile, kp, g)), (None, None, 0)),
                                            0, 2,
                                        )
                                        gA_k1 = cute.group_modes(
                                            cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile, kp + cutlass.Int32(1), g)), (None, None, 0)),
                                            0, 2,
                                        )
                                    gB_k0 = cute.group_modes(
                                        cute.slice_(cute.local_tile(mB_tma, (128, B_COLS, 1), (n_tile, kp, g)), (None, None, 0)),
                                        0, 2,
                                    )
                                    gB_k1 = cute.group_modes(
                                        cute.slice_(cute.local_tile(mB_tma, (128, B_COLS, 1), (n_tile, kp + cutlass.Int32(1), g)), (None, None, 0)),
                                        0, 2,
                                    )
                                    _issue_prefill_full_stage(
                                        tma_a, tma_b, sA_0, sB_0, gA_k0, gB_k0,
                                        sSF_base, gSA_p, gSB_p, sa_bytes, sa_tail, tx_bytes,
                                        mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity, cp_a, cp_b, ef_b,
                                    )
                                    gSA_p = gSA_p + gSA_step
                                    gSB_p = gSB_p + gSB_step
                                    _issue_prefill_full_stage(
                                        tma_a, tma_b, sA_1, sB_1, gA_k1, gB_k1,
                                        sSF_base + cutlass.Uint32(1024), gSA_p, gSB_p, sa_bytes, sa_tail, tx_bytes,
                                        mbar_full1_u32, mbar_empty1_u32, s_mbar.iterator + 1, empty_parity, cp_a, cp_b, ef_b,
                                    )
                                    gSA_p = gSA_p + gSA_step
                                    gSB_p = gSB_p + gSB_step
                                    empty_parity = empty_parity ^ cutlass.Int32(1)
                                    kp = kp + cutlass.Int32(2)
                            else:
                                while kp < num_kp:
                                    if cutlass.const_expr(COMPACT == 1):
                                        gA_tile = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile, kp)), 0, 2)
                                    else:
                                        gA_tile = cute.group_modes(
                                            cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile, kp, g)), (None, None, 0)),
                                            0, 2,
                                        )
                                    gB_tile = cute.group_modes(
                                        cute.slice_(cute.local_tile(mB_tma, (128, B_COLS, 1), (n_tile, kp, g)), (None, None, 0)),
                                        0, 2,
                                    )
                                    if stage == cutlass.Int32(0):
                                        _issue_prefill_full_stage(
                                            tma_a, tma_b, sA_0, sB_0, gA_tile, gB_tile,
                                            sSF_base, gSA_p, gSB_p, sa_bytes, sa_tail, tx_bytes,
                                            mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity, cp_a, cp_b, ef_b,
                                        )
                                    else:
                                        _issue_prefill_full_stage(
                                            tma_a, tma_b, sA_1, sB_1, gA_tile, gB_tile,
                                            sSF_base + cutlass.Uint32(1024), gSA_p, gSB_p, sa_bytes, sa_tail, tx_bytes,
                                            mbar_full1_u32, mbar_empty1_u32, s_mbar.iterator + 1, empty_parity, cp_a, cp_b, ef_b,
                                        )
                                    gSA_p = gSA_p + gSA_step
                                    gSB_p = gSB_p + gSB_step
                                    stage = stage ^ cutlass.Int32(1)
                                    if stage == cutlass.Int32(0):
                                        empty_parity = empty_parity ^ cutlass.Int32(1)
                                    kp = kp + cutlass.Int32(1)
                        else:
                            while kp < num_kp:
                                if cutlass.const_expr(COMPACT == 1):
                                    gA_tile = cute.group_modes(cute.local_tile(mA_tma, (128, 128), (m_tma_tile, kp)), 0, 2)
                                else:
                                    gA_tile = cute.group_modes(
                                        cute.slice_(cute.local_tile(mA_tma, (128, 128, 1), (m_tma_tile, kp, g)), (None, None, 0)),
                                        0, 2,
                                    )
                                gB_tile = cute.group_modes(
                                    cute.slice_(cute.local_tile(mB_tma, (128, B_COLS, 1), (n_tile, kp, g)), (None, None, 0)),
                                    0, 2,
                                )
                                _dispatch_prefill_stage(
                                    stage, tma_a, tma_b, sA, sB, gA_tile, gB_tile,
                                    sSF_base, gSA_p, gSB_p, sa_bytes, sa_tail, tx_bytes,
                                    mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity, cp_a, cp_b, ef_b, STAGES,
                                )
                                gSA_p = gSA_p + gSA_step
                                gSB_p = gSB_p + gSB_step
                                stage = stage + cutlass.Int32(1)
                                if stage == cutlass.Int32(STAGES):
                                    stage = cutlass.Int32(0)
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

            a_row0 = m_w_base + (lane & cutlass.Int32(15))
            a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
            ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

            b_row0 = n_w_base + lane
            b_c0 = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
            ldB_off0 = cutlass.Uint32((b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))
            src_lo, src_hi, sel_pmt = _fp4_ldsm_constants(lane)

            la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
            lb_row = n_w_base + group
            sSA_rel = cutlass.Uint32(la_row << cutlass.Int32(2))
            sSB_rel = cutlass.Uint32(512 + (lb_row << cutlass.Int32(2)))

            inter = N >> cutlass.Int32(1)
            num_kp_out = inter >> cutlass.Int32(7)
            D_base = cutlass.Uint64(D_u32.iterator.toint())

            # Pre-PDL-wait decode of tile 0 (masked_m / blk0 are grandparent-or-older)
            g = cutlass.Int32(0)
            m_tile_in_g = cutlass.Int32(0)
            n_tile = cutlass.Int32(0)
            rows_valid = cutlass.Int32(0)
            row_base = cutlass.Int64(0)
            if bidx < total_tiles:
                m_glob, n_tile = _decode_tile_id(bidx, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                rows_valid = masked_m[g]
                if rows_valid > max_rows:
                    rows_valid = max_rows
                if cutlass.const_expr(COMPACT == 1):
                    row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
                else:
                    row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)

            if pdl == cutlass.Int32(2):
                pdl_wait_fence()
            if bidx >= total_tiles:
                if pdl != cutlass.Int32(0):
                    if tidx == cutlass.Int32(0):
                        pdl_launch_dependents_fence()

            acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4), stride=(16, 4, 1)), cutlass.Float32)

            stage = cutlass.Int32(0)
            full_parity = cutlass.Int32(0)
            tile_id = bidx
            while tile_id < total_tiles:
                if tile_id + gdim >= total_tiles:
                    if pdl != cutlass.Int32(0):
                        if tidx == cutlass.Int32(0):
                            pdl_launch_dependents_fence()
                m_tile_base = m_tile_in_g << cutlass.Int32(7)
                n_tile_base = n_tile << cutlass.Int32(7)

                acc.fill(0.0)

                kp = cutlass.Int32(0)
                if cutlass.const_expr(STAGES == 2):
                    if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                        while kp < num_kp:
                            mbarrier_wait_u32(mbar_full0_u32, full_parity)
                            _prefill_compute_bk128(
                                sA_base, sB_base, sSF_base,
                                ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                                acc, mbar_empty0_u32, src_lo, src_hi, sel_pmt,
                            )
                            mbarrier_wait_u32(mbar_full1_u32, full_parity)
                            _prefill_compute_bk128(
                                sA_base + cutlass.Uint32(16384),
                                sB_base + cutlass.Uint32(SB_STAGE_BYTES),
                                sSF_base + cutlass.Uint32(1024),
                                ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                                acc, mbar_empty1_u32, src_lo, src_hi, sel_pmt,
                            )
                            full_parity = full_parity ^ cutlass.Int32(1)
                            kp = kp + cutlass.Int32(2)
                    else:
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
                                st_b = sB_base + cutlass.Uint32(SB_STAGE_BYTES)
                                st_sf = sSF_base + cutlass.Uint32(1024)

                            mbarrier_wait_u32(mbar_f, full_parity)
                            _prefill_compute_bk128(
                                st_a, st_b, st_sf,
                                ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                                acc, mbar_e, src_lo, src_hi, sel_pmt,
                            )

                            stage = stage ^ cutlass.Int32(1)
                            if stage == cutlass.Int32(0):
                                full_parity = full_parity ^ cutlass.Int32(1)
                            kp = kp + cutlass.Int32(1)
                else:
                    while kp < num_kp:
                        st_u = cutlass.Uint32(stage)
                        mbar_f = mbar_full0_u32 + (st_u << cutlass.Uint32(3))
                        mbar_e = mbar_empty0_u32 + (st_u << cutlass.Uint32(3))
                        st_a = sA_base + st_u * cutlass.Uint32(16384)
                        st_b = sB_base + st_u * cutlass.Uint32(SB_STAGE_BYTES)
                        st_sf = sSF_base + st_u * cutlass.Uint32(1024)

                        mbarrier_wait_u32(mbar_f, full_parity)
                        _prefill_compute_bk128(
                            st_a, st_b, st_sf,
                            ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                            acc, mbar_e, src_lo, src_hi, sel_pmt,
                        )

                        stage = stage + cutlass.Int32(1)
                        if stage == cutlass.Int32(STAGES):
                            stage = cutlass.Int32(0)
                            full_parity = full_parity ^ cutlass.Int32(1)
                        kp = kp + cutlass.Int32(1)

                # --- Epilogue (overlaps 100% with next tile's TMA loads in warp 8!) ---
                if cutlass.const_expr(EPI == 0):
                    col_base = n_tile_base + n_w_base
                    for mi in cutlass.range_constexpr(4):
                        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                        r_in1 = r_in0 + cutlass.Int32(8)
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                            f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                            f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
                            f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
                            D_base, row_base, r_in0, rows_valid, N, col_base, tid,
                        )
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                            f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                            f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
                            f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
                            D_base, row_base, r_in1, rows_valid, N, col_base, tid,
                        )

                if cutlass.const_expr(EPI == 1):
                    if cutlass.const_expr(COMPACT == 1):
                        sd_base = row_base
                        sd_stride = cutlass.Int64(act_rows)
                    else:
                        sd_base = cutlass.Int64(g) * cutlass.Int64(num_kp_out) * cutlass.Int64(m_cap)
                        sd_stride = cutlass.Int64(m_cap)
                    # Call 1 (mi=0..1) and Call 2 (mi=2..3) touch disjoint halves of s_amax[0..511]
                    # -> sync_after_reads=0 is race-free across persistent tiles (saves 1 bar.sync/tile).
                    _swiglu_bn128_2mi_epilogue(
                        acc, 0, s_amax_base, D_u32, SD_u8, row_base, sd_base, sd_stride,
                        m_tile_base, m_w_base, rows_valid, n_tile_base, wn, inter, lane, group, tid,
                        0, 7, 256,
                    )
                    _swiglu_bn128_2mi_epilogue(
                        acc, 2, s_amax_base, D_u32, SD_u8, row_base, sd_base, sd_stride,
                        m_tile_base, m_w_base, rows_valid, n_tile_base, wn, inter, lane, group, tid,
                        0, 7, 256,
                    )


                tile_id = tile_id + gdim
                if tile_id < total_tiles:
                    m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                    g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                    rows_valid = masked_m[g]
                    if rows_valid > max_rows:
                        rows_valid = max_rows
                    if cutlass.const_expr(COMPACT == 1):
                        row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
                    else:
                        row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)
    else:
        if pdl == cutlass.Int32(2):
            pdl_wait_fence()
        if pdl != cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                pdl_launch_dependents_fence()


@cute.jit
def _issue_tma_stage_3d(
    tma_a: cute.CopyAtom,
    tma_b: cute.CopyAtom,
    sA_st: cute.Tensor,
    sB_st: cute.Tensor,
    gA_tile: cute.Tensor,
    gB_tile: cute.Tensor,
    sSF_st_u32: cutlass.Uint32,
    gSA_p: cutlass.Uint64,
    gSB_p: cutlass.Uint64,
    sa_bytes: cutlass.Uint32,
    sa_tail: cutlass.Int32,
    sb_bytes: cutlass.Uint32,
    tx_bytes: cutlass.Uint32,
    mbar_full_u32: cutlass.Uint32,
    mbar_empty_u32: cutlass.Uint32,
    mbar_full_ptr,
    empty_parity: cutlass.Int32,
    cp_a: cutlass.Int64,
    cp_b_ef: cutlass.Int64,
    use_ef_b: cutlass.Int32,
    sa_sf_bytes: cutlass.Constexpr[int],
):
    """Single-lane 3D TMA A/B + 1D TMA SA/SB (with scalar tail) stage issue."""
    mbarrier_wait_u32(mbar_empty_u32, empty_parity)
    tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA_st, gA_tile)
    tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB_st, gB_tile)
    mbarrier_expect_tx_u32(mbar_full_u32, tx_bytes)
    if sa_bytes != cutlass.Uint32(0):
        cp_async_bulk_1d(sSF_st_u32, gSA_p, sa_bytes, mbar_full_u32)
    cp_async_bulk_1d(sSF_st_u32 + cutlass.Uint32(sa_sf_bytes), gSB_p, sb_bytes, mbar_full_u32)
    cute.copy(tma_a, tAgA, tAsA, tma_bar_ptr=mbar_full_ptr, cache_policy=cp_a)
    if use_ef_b != cutlass.Int32(0):
        cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=mbar_full_ptr, cache_policy=cp_b_ef)
    else:
        cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=mbar_full_ptr)
    _load_sa_tail(sSF_st_u32, gSA_p, sa_bytes, sa_tail)
    mbarrier_arrive_u32(mbar_full_u32)


@cute.jit
def _dispatch_tma_stage_3d(
    stage: cutlass.Int32,
    tma_a: cute.CopyAtom,
    tma_b: cute.CopyAtom,
    sA: cute.Tensor,
    sB: cute.Tensor,
    gA_tile: cute.Tensor,
    gB_tile: cute.Tensor,
    sSF_base: cutlass.Uint32,
    gSA_p: cutlass.Uint64,
    gSB_p: cutlass.Uint64,
    sa_bytes: cutlass.Uint32,
    sa_tail: cutlass.Int32,
    sb_bytes: cutlass.Uint32,
    tx_bytes: cutlass.Uint32,
    mbar_full0_u32: cutlass.Uint32,
    mbar_empty0_u32: cutlass.Uint32,
    s_mbar: cute.Tensor,
    empty_parity: cutlass.Int32,
    cp_a: cutlass.Int64,
    cp_b_ef: cutlass.Int64,
    use_ef_b: cutlass.Int32,
    STAGES: cutlass.Constexpr[int],
    SA_SF_BYTES: cutlass.Constexpr[int],
    SF_STAGE_BYTES: cutlass.Constexpr[int],
):
    for st in cutlass.range_constexpr(STAGES):
        if stage == cutlass.Int32(st):
            sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
            sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
            _issue_tma_stage_3d(
                tma_a, tma_b, sA_st, sB_st, gA_tile, gB_tile,
                sSF_base + cutlass.Uint32(st * SF_STAGE_BYTES),
                gSA_p, gSB_p, sa_bytes, sa_tail, sb_bytes, tx_bytes,
                mbar_full0_u32 + cutlass.Uint32(st * 8),
                mbar_empty0_u32 + cutlass.Uint32(st * 8),
                s_mbar.iterator + st, empty_parity, cp_a, cp_b_ef, use_ef_b, SA_SF_BYTES,
            )


@cute.jit
def _tma_dec_compute_bk128(
    sA_stage: cutlass.Uint32,
    sB_stage: cutlass.Uint32,
    sSF_stage: cutlass.Uint32,
    ldA_off0: cutlass.Uint32,
    ldB_off0: cutlass.Uint32,
    sSA_rel: cutlass.Uint32,
    sSB_rel: cutlass.Uint32,
    acc: cute.Tensor,
    mbar_empty_u32: cutlass.Uint32,
    MI: cutlass.Constexpr[int],
    NI: cutlass.Constexpr[int],
    src_lo: cutlass.Int32,
    src_hi: cutlass.Int32,
    sel_pmt: cutlass.Uint32,
):
    """Execute one BK=128 stage for (MI=1,NI=2), (MI=1,NI=4), (MI=2,NI=4), or (MI=2,NI=8).

    Issues Issue #11 mandatory fence_proxy_async_cta() + mbarrier_arrive_u32(mbar_empty_u32)
    immediately after all SMEM reads for the stage complete (overlapping TMA refill with k32=3 MMAs!).
    """
    sf_a = sSF_stage + sSA_rel
    sf_b = sSF_stage + sSB_rel
    sfa0 = lds32(sf_a)
    sfb0 = lds32(sf_b)
    sfb1 = lds32(sf_b + cutlass.Uint32(32))

    if cutlass.const_expr(MI == 1 and NI == 2):
        # BM=16, BN=64 (16x16/warp -> 8 QMMAs/stage)
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
        b0_0, b0_1, b1_0, b1_1 = _load_b2_fp4_n16k32(sB_stage + ldB_off0, src_lo, src_hi, sel_pmt)

        for k32 in cutlass.range_constexpr(3):
            xor_nxt_a = (k32 + 1) * 32
            xor_nxt_b = (k32 + 1) * (16)
            ldA_nxt = ldA_off0 ^ cutlass.Uint32(xor_nxt_a)
            ldB_nxt = ldB_off0 ^ cutlass.Uint32(xor_nxt_b)

            na0_0, na0_1, na0_2, na0_3 = ldmatrix_x4(sA_stage + ldA_nxt)
            r0, r1, r2, r3 = _moe_mma_step(
                acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3],
                a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, k32,
            )
            acc[0, 0, 0] = r0
            acc[0, 0, 1] = r1
            acc[0, 0, 2] = r2
            acc[0, 0, 3] = r3

            nb0_0, nb0_1, nb1_0, nb1_1 = ldmatrix_x4(sB_stage + ldB_nxt)
            r0, r1, r2, r3 = _moe_mma_step(
                acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3],
                a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, k32,
            )
            acc[0, 1, 0] = r0
            acc[0, 1, 1] = r1
            acc[0, 1, 2] = r2
            acc[0, 1, 3] = r3

            a0_0 = na0_0
            a0_1 = na0_1
            a0_2 = na0_2
            a0_3 = na0_3
            b0_0, b0_1 = unpack_ldsm_fp4_n8k32(nb0_0, src_lo, src_hi, sel_pmt)
            b1_0, b1_1 = unpack_ldsm_fp4_n8k32(nb0_1, src_lo, src_hi, sel_pmt)

        # All SMEM reads for k32=0..3 already complete! Release empty barrier before trailing MMAs.
        fence_proxy_async_cta()
        mbarrier_arrive_u32(mbar_empty_u32)

        r0, r1, r2, r3 = _moe_mma_step(
            acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3],
            a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, 3,
        )
        acc[0, 0, 0] = r0
        acc[0, 0, 1] = r1
        acc[0, 0, 2] = r2
        acc[0, 0, 3] = r3
        r0, r1, r2, r3 = _moe_mma_step(
            acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3],
            a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, 3,
        )
        acc[0, 1, 0] = r0
        acc[0, 1, 1] = r1
        acc[0, 1, 2] = r2
        acc[0, 1, 3] = r3

    if cutlass.const_expr(MI == 1 and NI == 4):
        # BM=16, BN=128 (16x32/warp -> 16 QMMAs/stage)
        sfb2 = lds32(sf_b + cutlass.Uint32(64))
        sfb3 = lds32(sf_b + cutlass.Uint32(96))
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1 = _load_b4_fp4_n32k32(
            sB_stage + ldB_off0, src_lo, src_hi, sel_pmt,
        )
        for k32 in cutlass.range_constexpr(3):
            ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
            ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 16)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
                acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3],
                a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb0, k32, k32,
            )
            acc[0, 0, 0] = r0; acc[0, 0, 1] = r1; acc[0, 0, 2] = r2; acc[0, 0, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
                acc[0, 1, 0], acc[0, 1, 1], acc[0, 1, 2], acc[0, 1, 3],
                a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb1, k32, k32,
            )
            acc[0, 1, 0] = r0; acc[0, 1, 1] = r1; acc[0, 1, 2] = r2; acc[0, 1, 3] = r3
            bw0, bw1, bw2, bw3 = ldmatrix_x4(sB_stage + ldB_nxt)
            na0_0, na0_1, na0_2, na0_3 = ldmatrix_x4(sA_stage + ldA_nxt)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
                acc[0, 2, 0], acc[0, 2, 1], acc[0, 2, 2], acc[0, 2, 3],
                a0_0, a0_1, a0_2, a0_3, b2_0, b2_1, sfa0, sfb2, k32, k32,
            )
            acc[0, 2, 0] = r0; acc[0, 2, 1] = r1; acc[0, 2, 2] = r2; acc[0, 2, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(
                acc[0, 3, 0], acc[0, 3, 1], acc[0, 3, 2], acc[0, 3, 3],
                a0_0, a0_1, a0_2, a0_3, b3_0, b3_1, sfa0, sfb3, k32, k32,
            )
            acc[0, 3, 0] = r0; acc[0, 3, 1] = r1; acc[0, 3, 2] = r2; acc[0, 3, 3] = r3
            a0_0 = na0_0; a0_1 = na0_1; a0_2 = na0_2; a0_3 = na0_3
            b0_0, b0_1 = unpack_ldsm_fp4_n8k32(bw0, src_lo, src_hi, sel_pmt)
            b1_0, b1_1 = unpack_ldsm_fp4_n8k32(bw1, src_lo, src_hi, sel_pmt)
            b2_0, b2_1 = unpack_ldsm_fp4_n8k32(bw2, src_lo, src_hi, sel_pmt)
            b3_0, b3_1 = unpack_ldsm_fp4_n8k32(bw3, src_lo, src_hi, sel_pmt)
        fence_proxy_async_cta()
        mbarrier_arrive_u32(mbar_empty_u32)
        _mma_row4(
            acc, 0, a0_0, a0_1, a0_2, a0_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa0, sfb0, sfb1, sfb2, sfb3, 3,
        )

    if cutlass.const_expr(MI == 2 and NI == 4):
        # BM=32/64, BN=128 (32x32/warp -> 32 QMMAs/stage)
        sfa1 = lds32(sf_a + cutlass.Uint32(64))
        sfb2 = lds32(sf_b + cutlass.Uint32(64))
        sfb3 = lds32(sf_b + cutlass.Uint32(96))
        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_off0 + cutlass.Uint32(2048))
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1 = _load_b4_fp4_n32k32(
            sB_stage + ldB_off0, src_lo, src_hi, sel_pmt,
        )
        for k32 in cutlass.range_constexpr(3):
            ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
            ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 16)
            _mma_row4(
                acc, 0, a0_0, a0_1, a0_2, a0_3,
                b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                sfa0, sfb0, sfb1, sfb2, sfb3, k32,
            )
            a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_nxt)
            bw0, bw1, bw2, bw3 = ldmatrix_x4(sB_stage + ldB_nxt)
            _mma_row4(
                acc, 1, a1_0, a1_1, a1_2, a1_3,
                b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
                sfa1, sfb0, sfb1, sfb2, sfb3, k32,
            )
            a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_nxt + cutlass.Uint32(2048))
            b0_0, b0_1 = unpack_ldsm_fp4_n8k32(bw0, src_lo, src_hi, sel_pmt)
            b1_0, b1_1 = unpack_ldsm_fp4_n8k32(bw1, src_lo, src_hi, sel_pmt)
            b2_0, b2_1 = unpack_ldsm_fp4_n8k32(bw2, src_lo, src_hi, sel_pmt)
            b3_0, b3_1 = unpack_ldsm_fp4_n8k32(bw3, src_lo, src_hi, sel_pmt)
        fence_proxy_async_cta()
        mbarrier_arrive_u32(mbar_empty_u32)
        _mma_row4(
            acc, 0, a0_0, a0_1, a0_2, a0_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa0, sfb0, sfb1, sfb2, sfb3, 3,
        )
        _mma_row4(
            acc, 1, a1_0, a1_1, a1_2, a1_3,
            b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1,
            sfa1, sfb0, sfb1, sfb2, sfb3, 3,
        )

    if cutlass.const_expr(MI == 2 and NI == 8):
        # BM=64, BN=256 (32x64/warp -> 64 QMMAs/stage)
        sfa1 = lds32(sf_a + cutlass.Uint32(64))
        sfb2 = lds32(sf_b + cutlass.Uint32(64))
        sfb3 = lds32(sf_b + cutlass.Uint32(96))
        sfb4 = lds32(sf_b + cutlass.Uint32(128))
        sfb5 = lds32(sf_b + cutlass.Uint32(160))
        sfb6 = lds32(sf_b + cutlass.Uint32(192))
        sfb7 = lds32(sf_b + cutlass.Uint32(224))

        a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_off0)
        a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_off0 + cutlass.Uint32(2048))
        b0_0, b0_1, b1_0, b1_1, b2_0, b2_1, b3_0, b3_1 = _load_b4_fp4_n32k32(
            sB_stage + ldB_off0, src_lo, src_hi, sel_pmt,
        )
        for k32 in cutlass.range_constexpr(3):
            ldB_cur = ldB_off0 ^ cutlass.Uint32(k32 * 16)
            ldA_nxt = ldA_off0 ^ cutlass.Uint32((k32 + 1) * 32)
            ldB_nxt = ldB_off0 ^ cutlass.Uint32((k32 + 1) * 16)
            for mi_i in cutlass.range_constexpr(2):
                sfa_i = sfa0 if mi_i == 0 else sfa1
                ai0, ai1, ai2, ai3 = (a0_0, a0_1, a0_2, a0_3) if mi_i == 0 else (a1_0, a1_1, a1_2, a1_3)
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 0, 0], acc[mi_i, 0, 1], acc[mi_i, 0, 2], acc[mi_i, 0, 3], ai0, ai1, ai2, ai3, b0_0, b0_1, sfa_i, sfb0, k32, k32)
                acc[mi_i, 0, 0] = r0; acc[mi_i, 0, 1] = r1; acc[mi_i, 0, 2] = r2; acc[mi_i, 0, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 1, 0], acc[mi_i, 1, 1], acc[mi_i, 1, 2], acc[mi_i, 1, 3], ai0, ai1, ai2, ai3, b1_0, b1_1, sfa_i, sfb1, k32, k32)
                acc[mi_i, 1, 0] = r0; acc[mi_i, 1, 1] = r1; acc[mi_i, 1, 2] = r2; acc[mi_i, 1, 3] = r3
            bw0, bw1, bw2, bw3 = ldmatrix_x4(sB_stage + ldB_cur + cutlass.Uint32(2048))
            for mi_i in cutlass.range_constexpr(2):
                sfa_i = sfa0 if mi_i == 0 else sfa1
                ai0, ai1, ai2, ai3 = (a0_0, a0_1, a0_2, a0_3) if mi_i == 0 else (a1_0, a1_1, a1_2, a1_3)
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 2, 0], acc[mi_i, 2, 1], acc[mi_i, 2, 2], acc[mi_i, 2, 3], ai0, ai1, ai2, ai3, b2_0, b2_1, sfa_i, sfb2, k32, k32)
                acc[mi_i, 2, 0] = r0; acc[mi_i, 2, 1] = r1; acc[mi_i, 2, 2] = r2; acc[mi_i, 2, 3] = r3
                r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 3, 0], acc[mi_i, 3, 1], acc[mi_i, 3, 2], acc[mi_i, 3, 3], ai0, ai1, ai2, ai3, b3_0, b3_1, sfa_i, sfb3, k32, k32)
                acc[mi_i, 3, 0] = r0; acc[mi_i, 3, 1] = r1; acc[mi_i, 3, 2] = r2; acc[mi_i, 3, 3] = r3
            b0_0, b0_1 = unpack_ldsm_fp4_n8k32(bw0, src_lo, src_hi, sel_pmt)
            b1_0, b1_1 = unpack_ldsm_fp4_n8k32(bw1, src_lo, src_hi, sel_pmt)
            b2_0, b2_1 = unpack_ldsm_fp4_n8k32(bw2, src_lo, src_hi, sel_pmt)
            b3_0, b3_1 = unpack_ldsm_fp4_n8k32(bw3, src_lo, src_hi, sel_pmt)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[0, 4, 0], acc[0, 4, 1], acc[0, 4, 2], acc[0, 4, 3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, sfa0, sfb4, k32, k32)
            acc[0, 4, 0] = r0; acc[0, 4, 1] = r1; acc[0, 4, 2] = r2; acc[0, 4, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[0, 5, 0], acc[0, 5, 1], acc[0, 5, 2], acc[0, 5, 3], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, sfa0, sfb5, k32, k32)
            acc[0, 5, 0] = r0; acc[0, 5, 1] = r1; acc[0, 5, 2] = r2; acc[0, 5, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[0, 6, 0], acc[0, 6, 1], acc[0, 6, 2], acc[0, 6, 3], a0_0, a0_1, a0_2, a0_3, b2_0, b2_1, sfa0, sfb6, k32, k32)
            acc[0, 6, 0] = r0; acc[0, 6, 1] = r1; acc[0, 6, 2] = r2; acc[0, 6, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[0, 7, 0], acc[0, 7, 1], acc[0, 7, 2], acc[0, 7, 3], a0_0, a0_1, a0_2, a0_3, b3_0, b3_1, sfa0, sfb7, k32, k32)
            acc[0, 7, 0] = r0; acc[0, 7, 1] = r1; acc[0, 7, 2] = r2; acc[0, 7, 3] = r3
            a0_0, a0_1, a0_2, a0_3 = ldmatrix_x4(sA_stage + ldA_nxt)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[1, 4, 0], acc[1, 4, 1], acc[1, 4, 2], acc[1, 4, 3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, sfa1, sfb4, k32, k32)
            acc[1, 4, 0] = r0; acc[1, 4, 1] = r1; acc[1, 4, 2] = r2; acc[1, 4, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[1, 5, 0], acc[1, 5, 1], acc[1, 5, 2], acc[1, 5, 3], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, sfa1, sfb5, k32, k32)
            acc[1, 5, 0] = r0; acc[1, 5, 1] = r1; acc[1, 5, 2] = r2; acc[1, 5, 3] = r3
            bw0, bw1, bw2, bw3 = ldmatrix_x4(sB_stage + ldB_nxt)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[1, 6, 0], acc[1, 6, 1], acc[1, 6, 2], acc[1, 6, 3], a1_0, a1_1, a1_2, a1_3, b2_0, b2_1, sfa1, sfb6, k32, k32)
            acc[1, 6, 0] = r0; acc[1, 6, 1] = r1; acc[1, 6, 2] = r2; acc[1, 6, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[1, 7, 0], acc[1, 7, 1], acc[1, 7, 2], acc[1, 7, 3], a1_0, a1_1, a1_2, a1_3, b3_0, b3_1, sfa1, sfb7, k32, k32)
            acc[1, 7, 0] = r0; acc[1, 7, 1] = r1; acc[1, 7, 2] = r2; acc[1, 7, 3] = r3
            a1_0, a1_1, a1_2, a1_3 = ldmatrix_x4(sA_stage + ldA_nxt + cutlass.Uint32(2048))
            b0_0, b0_1 = unpack_ldsm_fp4_n8k32(bw0, src_lo, src_hi, sel_pmt)
            b1_0, b1_1 = unpack_ldsm_fp4_n8k32(bw1, src_lo, src_hi, sel_pmt)
            b2_0, b2_1 = unpack_ldsm_fp4_n8k32(bw2, src_lo, src_hi, sel_pmt)
            b3_0, b3_1 = unpack_ldsm_fp4_n8k32(bw3, src_lo, src_hi, sel_pmt)
        # k32 = 3: load final B half (ni=4..7), then release empty barrier BEFORE final 12 QMMAs!
        ldB_3 = ldB_off0 ^ cutlass.Uint32(48)
        for mi_i in cutlass.range_constexpr(2):
            sfa_i = sfa0 if mi_i == 0 else sfa1
            ai0, ai1, ai2, ai3 = (a0_0, a0_1, a0_2, a0_3) if mi_i == 0 else (a1_0, a1_1, a1_2, a1_3)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 0, 0], acc[mi_i, 0, 1], acc[mi_i, 0, 2], acc[mi_i, 0, 3], ai0, ai1, ai2, ai3, b0_0, b0_1, sfa_i, sfb0, 3, 3)
            acc[mi_i, 0, 0] = r0; acc[mi_i, 0, 1] = r1; acc[mi_i, 0, 2] = r2; acc[mi_i, 0, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 1, 0], acc[mi_i, 1, 1], acc[mi_i, 1, 2], acc[mi_i, 1, 3], ai0, ai1, ai2, ai3, b1_0, b1_1, sfa_i, sfb1, 3, 3)
            acc[mi_i, 1, 0] = r0; acc[mi_i, 1, 1] = r1; acc[mi_i, 1, 2] = r2; acc[mi_i, 1, 3] = r3
        bw0, bw1, bw2, bw3 = ldmatrix_x4(sB_stage + ldB_3 + cutlass.Uint32(2048))
        fence_proxy_async_cta()
        mbarrier_arrive_u32(mbar_empty_u32)
        for mi_i in cutlass.range_constexpr(2):
            sfa_i = sfa0 if mi_i == 0 else sfa1
            ai0, ai1, ai2, ai3 = (a0_0, a0_1, a0_2, a0_3) if mi_i == 0 else (a1_0, a1_1, a1_2, a1_3)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 2, 0], acc[mi_i, 2, 1], acc[mi_i, 2, 2], acc[mi_i, 2, 3], ai0, ai1, ai2, ai3, b2_0, b2_1, sfa_i, sfb2, 3, 3)
            acc[mi_i, 2, 0] = r0; acc[mi_i, 2, 1] = r1; acc[mi_i, 2, 2] = r2; acc[mi_i, 2, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 3, 0], acc[mi_i, 3, 1], acc[mi_i, 3, 2], acc[mi_i, 3, 3], ai0, ai1, ai2, ai3, b3_0, b3_1, sfa_i, sfb3, 3, 3)
            acc[mi_i, 3, 0] = r0; acc[mi_i, 3, 1] = r1; acc[mi_i, 3, 2] = r2; acc[mi_i, 3, 3] = r3
        b0_0, b0_1 = unpack_ldsm_fp4_n8k32(bw0, src_lo, src_hi, sel_pmt)
        b1_0, b1_1 = unpack_ldsm_fp4_n8k32(bw1, src_lo, src_hi, sel_pmt)
        b2_0, b2_1 = unpack_ldsm_fp4_n8k32(bw2, src_lo, src_hi, sel_pmt)
        b3_0, b3_1 = unpack_ldsm_fp4_n8k32(bw3, src_lo, src_hi, sel_pmt)
        for mi_i in cutlass.range_constexpr(2):
            sfa_i = sfa0 if mi_i == 0 else sfa1
            ai0, ai1, ai2, ai3 = (a0_0, a0_1, a0_2, a0_3) if mi_i == 0 else (a1_0, a1_1, a1_2, a1_3)
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 4, 0], acc[mi_i, 4, 1], acc[mi_i, 4, 2], acc[mi_i, 4, 3], ai0, ai1, ai2, ai3, b0_0, b0_1, sfa_i, sfb4, 3, 3)
            acc[mi_i, 4, 0] = r0; acc[mi_i, 4, 1] = r1; acc[mi_i, 4, 2] = r2; acc[mi_i, 4, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 5, 0], acc[mi_i, 5, 1], acc[mi_i, 5, 2], acc[mi_i, 5, 3], ai0, ai1, ai2, ai3, b1_0, b1_1, sfa_i, sfb5, 3, 3)
            acc[mi_i, 5, 0] = r0; acc[mi_i, 5, 1] = r1; acc[mi_i, 5, 2] = r2; acc[mi_i, 5, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 6, 0], acc[mi_i, 6, 1], acc[mi_i, 6, 2], acc[mi_i, 6, 3], ai0, ai1, ai2, ai3, b2_0, b2_1, sfa_i, sfb6, 3, 3)
            acc[mi_i, 6, 0] = r0; acc[mi_i, 6, 1] = r1; acc[mi_i, 6, 2] = r2; acc[mi_i, 6, 3] = r3
            r0, r1, r2, r3 = mma_m16n8k32_mxf8_mxf4_f32(acc[mi_i, 7, 0], acc[mi_i, 7, 1], acc[mi_i, 7, 2], acc[mi_i, 7, 3], ai0, ai1, ai2, ai3, b3_0, b3_1, sfa_i, sfb7, 3, 3)
            acc[mi_i, 7, 0] = r0; acc[mi_i, 7, 1] = r1; acc[mi_i, 7, 2] = r2; acc[mi_i, 7, 3] = r3


@cute.jit
def _moe_grouped_tma_ws_body(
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
    BM: cutlass.Constexpr[int],
    BN: cutlass.Constexpr[int],
    STAGES: cutlass.Constexpr[int],
    WM_WARPS: cutlass.Constexpr[int],
):
    """Unified Warp-Specialized 3D TMA Decode/Mid-M/PF64 body (160 or 288 threads).

    Handles BOTH masked (A[G, m_cap, K], g_a=g) and compact (A[1, R, K], g_a=0) in one 3D TMA
    kernel with pre-PDL-wait B/SFB TMA prefetch, single-barrier prefix scan, double-buffered
    SwiGLU s_amax, and a continuous cross-tile stage ring (ZERO drain between persistent tiles!).
    """
    BM_SHIFT = 4 if BM == 16 else (5 if BM == 32 else (6 if BM == 64 else 7))
    BM_MASK = BM - 1
    BN_SHIFT = 6 if BN == 64 else (7 if BN == 128 else 8)
    WN_SHIFT = 4 if BN == 64 else (5 if BN == 128 else 6)
    PROD_WARP = 4 * WM_WARPS
    MATH_THREADS = 128 * WM_WARPS
    BDIM = MATH_THREADS + 32
    MI = (BM // WM_WARPS) // 16
    NI = (BN // 4) // 8
    B_COLS = 64
    SA_STAGE_BYTES = BM * 128
    SB_STAGE_BYTES = BN * B_COLS
    SA_SF_BYTES = 512 if BM == 128 else (256 if BM == 64 else 128)
    SB_SF_BYTES = BN * 4
    SF_STAGE_BYTES = SA_SF_BYTES + SB_SF_BYTES
    FIXED_TX_BYTES = SA_STAGE_BYTES + SB_STAGE_BYTES + SB_SF_BYTES
    AMAX_BUF_BYTES = 4 * BM * 4

    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, sA_layout, byte_alignment=128)
    sB = smem.allocate_tensor(cutlass.Uint8, sB_layout, byte_alignment=128)
    s_tile_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_MAX_GROUPS + 1,)), byte_alignment=16)
    sSF = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((STAGES * SF_STAGE_BYTES,)), byte_alignment=128)
    s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2 * STAGES,)), byte_alignment=8)
    s_amax_base = cutlass.Uint32(0)
    if cutlass.const_expr(EPI == 1 and BN != 256):
        s_amax = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2 * 4 * BM,)), byte_alignment=16)
        s_amax_base = cutlass.Uint32(s_amax.iterator.toint())

    sA_base = cutlass.Uint32(sA.iterator.toint())
    sB_base = cutlass.Uint32(sB.iterator.toint())
    sSF_base = cutlass.Uint32(sSF.iterator.toint())
    mbar_full0_u32 = cutlass.Uint32(s_mbar.iterator.toint())
    mbar_empty0_u32 = mbar_full0_u32 + cutlass.Uint32(STAGES * 8)

    # Pre-PDL-wait prologue: zero sSF (initcheck-clean partial-M), descriptor prefetch,
    # mbarrier init, and prefix scan over grandparent-or-older masked_m (single CTA barrier for G <= 128!).
    _zero_sf_smem_moe(sSF_base, STAGES * SF_STAGE_BYTES, tidx, BDIM)
    if tidx == cutlass.Int32(0):
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
        for st in cutlass.range_constexpr(STAGES):
            mbarrier_init_u32(mbar_full0_u32 + cutlass.Uint32(st * 8), cutlass.Int32(1))
            mbarrier_init_u32(mbar_empty0_u32 + cutlass.Uint32(st * 8), cutlass.Int32(MATH_THREADS))
        fence_mbarrier_init_release()

    max_rows = m_cap
    if is_compact != cutlass.Int32(0):
        max_rows = act_rows

    if pdl == cutlass.Int32(1):
        pdl_wait_fence()

    _build_tile_prefix(s_tile_off, masked_m, num_groups, max_rows, perm_stride, tidx, BDIM, BM_SHIFT, BM_MASK)

    total_m_tiles = s_tile_off[num_groups]
    num_n_tiles = N >> cutlass.Int32(BN_SHIFT)
    total_tiles = total_m_tiles * num_n_tiles
    if total_tiles > cutlass.Int32(0):
        nt_u = cutlass.Uint32(num_n_tiles)
        nt_mask = nt_u - cutlass.Uint32(1)
        nt_pow2 = cutlass.Int32(0)
        if (nt_u & nt_mask) == cutlass.Uint32(0):
            nt_pow2 = cutlass.Int32(1)
        nt_shift = _bfind_u32_g(nt_u)
        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        num_kp = K >> cutlass.Int32(7)

        if warp_id == cutlass.Int32(PROD_WARP):
            # --- Producer Warp: single-lane continuous cross-tile 3D TMA + pre-wait B/SFB prefetch ---
            if lane == cutlass.Int32(0):
                gSA_base = cutlass.Uint64(SA_u32.iterator.toint())
                gSW_base = cutlass.Uint64(SW_u32.iterator.toint())
                gSB_step = cutlass.Uint64(cutlass.Int64(N) << cutlass.Int64(2))
                cp_a = _l2_evict_last_policy()
                cp_b_ef = _l2_evict_first_policy()
                EF_ROW_CAP = 192

                g0 = cutlass.Int32(0)
                g_a0 = cutlass.Int32(0)
                n_tile0 = cutlass.Int32(0)
                m_tma_tile0 = cutlass.Int32(0)
                sa_bytes0 = cutlass.Uint32(0)
                sa_tail0 = cutlass.Int32(0)
                tx_bytes0 = cutlass.Uint32(0)
                gSA_p0 = cutlass.Uint64(0)
                gSA_step0 = cutlass.Uint64(0)
                gSB_p0 = cutlass.Uint64(0)
                ef_b0 = cutlass.Int32(0)

                if bidx < total_tiles:
                    m_glob0, n_tile0 = _decode_tile_id(bidx, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                    g0, m_tile_in_g0 = _lookup_group_from_m_tile(s_tile_off, m_glob0, num_groups, perm_stride)
                    mm0 = masked_m[g0]
                    if mm0 <= cutlass.Int32(EF_ROW_CAP):
                        ef_b0 = cutlass.Int32(1)
                    m_tile_base0 = m_tile_in_g0 << cutlass.Int32(BM_SHIFT)
                    n_tile_base0 = n_tile0 << cutlass.Int32(BN_SHIFT)

                    g_a0 = g0
                    m_tma_tile0 = m_tile_in_g0
                    rows_valid0 = cutlass.Int32(0)
                    if is_compact != cutlass.Int32(0):
                        g_a0 = cutlass.Int32(0)
                        b0_0 = blk0[g0]
                        m_tma_tile0 = (b0_0 << cutlass.Int32(7 - BM_SHIFT)) + m_tile_in_g0
                        row_base0_i32 = b0_0 << cutlass.Int32(7)
                        rows_valid0 = min_i32(mm0, act_rows - row_base0_i32)
                        gSA_p0 = gSA_base + cutlass.Uint64((cutlass.Int64(row_base0_i32) + cutlass.Int64(m_tile_base0)) << cutlass.Int64(2))
                        gSA_step0 = cutlass.Uint64(cutlass.Int64(act_rows) << cutlass.Int64(2))
                    else:
                        rows_valid0 = min_i32(mm0, m_cap)
                        sa_g_off0 = cutlass.Int64(g0) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap) + cutlass.Int64(m_tile_base0)
                        gSA_p0 = gSA_base + cutlass.Uint64(sa_g_off0 << cutlass.Int64(2))
                        gSA_step0 = cutlass.Uint64(cutlass.Int64(m_cap) << cutlass.Int64(2))

                    sa_rows0 = min_i32(cutlass.Int32(BM), rows_valid0 - m_tile_base0)
                    if sa_rows0 < cutlass.Int32(0):
                        sa_rows0 = cutlass.Int32(0)
                    sa_bulk_rows0 = sa_rows0 & cutlass.Int32(~3)
                    sa_tail0 = sa_rows0 & cutlass.Int32(3)
                    sa_bytes0 = cutlass.Uint32(sa_bulk_rows0 << cutlass.Int32(2))
                    tx_bytes0 = cutlass.Uint32(FIXED_TX_BYTES) + sa_bytes0
                    sw_g_off0 = cutlass.Int64(g0) * cutlass.Int64(num_kp) * cutlass.Int64(N) + cutlass.Int64(n_tile_base0)
                    gSB_p0 = gSW_base + cutlass.Uint64(sw_g_off0 << cutlass.Int64(2))

                    # Pre-PDL-wait static weight prefetch (B + SFB) for tile 0 stages 0..STAGES-1
                    for st in cutlass.range_constexpr(STAGES):
                        if cutlass.Int32(st) < num_kp:
                            sB_st = cute.group_modes(cute.slice_(sB, (None, None, st)), 0, 2)
                            gB_pre = cute.group_modes(
                                cute.slice_(cute.local_tile(mB_tma, (BN, B_COLS, 1), (n_tile0, cutlass.Int32(st), g0)), (None, None, 0)),
                                0, 2,
                            )
                            tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB_st, gB_pre)
                            mbar_f_st = mbar_full0_u32 + cutlass.Uint32(st * 8)
                            mbarrier_expect_tx_u32(mbar_f_st, tx_bytes0)
                            cp_async_bulk_1d(
                                sSF_base + cutlass.Uint32(st * SF_STAGE_BYTES + SA_SF_BYTES),
                                gSB_p0,
                                cutlass.Uint32(SB_SF_BYTES),
                                mbar_f_st,
                            )
                            if ef_b0 != cutlass.Int32(0):
                                cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_b_ef)
                            else:
                                cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=s_mbar.iterator + st)
                            gSB_p0 = gSB_p0 + gSB_step

                if pdl == cutlass.Int32(2):
                    pdl_wait_fence()

                stage = cutlass.Int32(0)
                empty_parity = cutlass.Int32(1)
                if bidx < total_tiles:
                    # Finish tile 0 activation loads (A + SFA) for pre-waited stages 0..STAGES-1
                    for st in cutlass.range_constexpr(STAGES):
                        if cutlass.Int32(st) < num_kp:
                            sA_st = cute.group_modes(cute.slice_(sA, (None, None, st)), 0, 2)
                            gA_pre = cute.group_modes(
                                cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, cutlass.Int32(st), g_a0)), (None, None, 0)),
                                0, 2,
                            )
                            tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA_st, gA_pre)
                            mbar_f_st = mbar_full0_u32 + cutlass.Uint32(st * 8)
                            sSF_st = sSF_base + cutlass.Uint32(st * SF_STAGE_BYTES)
                            if sa_bytes0 != cutlass.Uint32(0):
                                cp_async_bulk_1d(
                                    sSF_st,
                                    gSA_p0,
                                    sa_bytes0,
                                    mbar_f_st,
                                )
                            cute.copy(tma_a, tAgA, tAsA, tma_bar_ptr=s_mbar.iterator + st, cache_policy=cp_a)
                            _load_sa_tail(sSF_st, gSA_p0, sa_bytes0, sa_tail0)
                            mbarrier_arrive_u32(mbar_f_st)
                            gSA_p0 = gSA_p0 + gSA_step0
                            stage = stage + cutlass.Int32(1)
                            if stage == cutlass.Int32(STAGES):
                                stage = cutlass.Int32(0)
                                empty_parity = empty_parity ^ cutlass.Int32(1)

                    # Finish remaining kp = STAGES..num_kp-1 of tile 0
                    kp0 = cutlass.Int32(STAGES)
                    if cutlass.const_expr(STAGES == 2):
                        sA_0 = cute.group_modes(cute.slice_(sA, (None, None, 0)), 0, 2)
                        sA_1 = cute.group_modes(cute.slice_(sA, (None, None, 1)), 0, 2)
                        sB_0 = cute.group_modes(cute.slice_(sB, (None, None, 0)), 0, 2)
                        sB_1 = cute.group_modes(cute.slice_(sB, (None, None, 1)), 0, 2)
                        if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                            while kp0 < num_kp:
                                gA_e0 = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, kp0, g_a0)), (None, None, 0)), 0, 2)
                                gB_e0 = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, B_COLS, 1), (n_tile0, kp0, g0)), (None, None, 0)), 0, 2)
                                _issue_tma_stage_3d(
                                    tma_a, tma_b, sA_0, sB_0, gA_e0, gB_e0,
                                    sSF_base, gSA_p0, gSB_p0, sa_bytes0, sa_tail0, cutlass.Uint32(SB_SF_BYTES), tx_bytes0,
                                    mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity,
                                    cp_a, cp_b_ef, ef_b0, SA_SF_BYTES,
                                )
                                gSA_p0 = gSA_p0 + gSA_step0
                                gSB_p0 = gSB_p0 + gSB_step
                                kp0_1 = kp0 + cutlass.Int32(1)
                                gA_e1 = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, kp0_1, g_a0)), (None, None, 0)), 0, 2)
                                gB_e1 = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, B_COLS, 1), (n_tile0, kp0_1, g0)), (None, None, 0)), 0, 2)
                                _issue_tma_stage_3d(
                                    tma_a, tma_b, sA_1, sB_1, gA_e1, gB_e1,
                                    sSF_base + cutlass.Uint32(SF_STAGE_BYTES), gSA_p0, gSB_p0, sa_bytes0, sa_tail0, cutlass.Uint32(SB_SF_BYTES), tx_bytes0,
                                    mbar_full0_u32 + cutlass.Uint32(8), mbar_empty0_u32 + cutlass.Uint32(8), s_mbar.iterator + 1, empty_parity,
                                    cp_a, cp_b_ef, ef_b0, SA_SF_BYTES,
                                )
                                gSA_p0 = gSA_p0 + gSA_step0
                                gSB_p0 = gSB_p0 + gSB_step
                                empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp0 = kp0 + cutlass.Int32(2)
                        else:
                            while kp0 < num_kp:
                                gA_t0 = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, kp0, g_a0)), (None, None, 0)), 0, 2)
                                gB_t0 = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, B_COLS, 1), (n_tile0, kp0, g0)), (None, None, 0)), 0, 2)
                                _dispatch_tma_stage_3d(
                                    stage, tma_a, tma_b, sA, sB, gA_t0, gB_t0,
                                    sSF_base, gSA_p0, gSB_p0, sa_bytes0, sa_tail0, cutlass.Uint32(SB_SF_BYTES), tx_bytes0,
                                    mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity,
                                    cp_a, cp_b_ef, ef_b0,
                                    STAGES, SA_SF_BYTES, SF_STAGE_BYTES,
                                )
                                gSA_p0 = gSA_p0 + gSA_step0
                                gSB_p0 = gSB_p0 + gSB_step
                                stage = stage ^ cutlass.Int32(1)
                                if stage == cutlass.Int32(0):
                                    empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp0 = kp0 + cutlass.Int32(1)
                    else:
                        while kp0 < num_kp:
                            gA_t0 = cute.group_modes(
                                cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile0, kp0, g_a0)), (None, None, 0)),
                                0, 2,
                            )
                            gB_t0 = cute.group_modes(
                                cute.slice_(cute.local_tile(mB_tma, (BN, B_COLS, 1), (n_tile0, kp0, g0)), (None, None, 0)),
                                0, 2,
                            )
                            _dispatch_tma_stage_3d(
                                stage, tma_a, tma_b, sA, sB, gA_t0, gB_t0,
                                sSF_base, gSA_p0, gSB_p0, sa_bytes0, sa_tail0, cutlass.Uint32(SB_SF_BYTES), tx_bytes0,
                                mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity,
                                cp_a, cp_b_ef, ef_b0,
                                STAGES, SA_SF_BYTES, SF_STAGE_BYTES,
                            )
                            gSA_p0 = gSA_p0 + gSA_step0
                            gSB_p0 = gSB_p0 + gSB_step
                            stage = stage + cutlass.Int32(1)
                            if stage == cutlass.Int32(STAGES):
                                stage = cutlass.Int32(0)
                                empty_parity = empty_parity ^ cutlass.Int32(1)
                            kp0 = kp0 + cutlass.Int32(1)

                    # Subsequent persistent tiles in continuous cross-tile TMA ring
                    tile_id = bidx + gdim
                    while tile_id < total_tiles:
                        m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                        g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                        mm = masked_m[g]
                        ef_b = cutlass.Int32(0)
                        if mm <= cutlass.Int32(EF_ROW_CAP):
                            ef_b = cutlass.Int32(1)
                        m_tile_base = m_tile_in_g << cutlass.Int32(BM_SHIFT)
                        n_tile_base = n_tile << cutlass.Int32(BN_SHIFT)

                        g_a = g
                        m_tma_tile = m_tile_in_g
                        rows_valid_g = cutlass.Int32(0)
                        gSA_p = cutlass.Uint64(0)
                        gSA_step = cutlass.Uint64(0)
                        if is_compact != cutlass.Int32(0):
                            g_a = cutlass.Int32(0)
                            b0 = blk0[g]
                            m_tma_tile = (b0 << cutlass.Int32(7 - BM_SHIFT)) + m_tile_in_g
                            row_base_i32 = b0 << cutlass.Int32(7)
                            rows_valid_g = min_i32(mm, act_rows - row_base_i32)
                            gSA_p = gSA_base + cutlass.Uint64((cutlass.Int64(row_base_i32) + cutlass.Int64(m_tile_base)) << cutlass.Int64(2))
                            gSA_step = cutlass.Uint64(cutlass.Int64(act_rows) << cutlass.Int64(2))
                        else:
                            rows_valid_g = min_i32(mm, m_cap)
                            sa_g_off = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(m_cap) + cutlass.Int64(m_tile_base)
                            gSA_p = gSA_base + cutlass.Uint64(sa_g_off << cutlass.Int64(2))
                            gSA_step = cutlass.Uint64(cutlass.Int64(m_cap) << cutlass.Int64(2))

                        sa_rows = min_i32(cutlass.Int32(BM), rows_valid_g - m_tile_base)
                        if sa_rows < cutlass.Int32(0):
                            sa_rows = cutlass.Int32(0)
                        sa_bulk_rows = sa_rows & cutlass.Int32(~3)
                        sa_tail = sa_rows & cutlass.Int32(3)
                        sa_bytes = cutlass.Uint32(sa_bulk_rows << cutlass.Int32(2))
                        tx_bytes = cutlass.Uint32(FIXED_TX_BYTES) + sa_bytes
                        sw_g_off = cutlass.Int64(g) * cutlass.Int64(num_kp) * cutlass.Int64(N) + cutlass.Int64(n_tile_base)
                        gSB_p = gSW_base + cutlass.Uint64(sw_g_off << cutlass.Int64(2))

                        kp = cutlass.Int32(0)
                        if cutlass.const_expr(STAGES == 2):
                            sA_0 = cute.group_modes(cute.slice_(sA, (None, None, 0)), 0, 2)
                            sA_1 = cute.group_modes(cute.slice_(sA, (None, None, 1)), 0, 2)
                            sB_0 = cute.group_modes(cute.slice_(sB, (None, None, 0)), 0, 2)
                            sB_1 = cute.group_modes(cute.slice_(sB, (None, None, 1)), 0, 2)
                            if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                                while kp < num_kp:
                                    gA_k0 = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile, kp, g_a)), (None, None, 0)), 0, 2)
                                    gB_k0 = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, B_COLS, 1), (n_tile, kp, g)), (None, None, 0)), 0, 2)
                                    _issue_tma_stage_3d(
                                        tma_a, tma_b, sA_0, sB_0, gA_k0, gB_k0,
                                        sSF_base, gSA_p, gSB_p, sa_bytes, sa_tail, cutlass.Uint32(SB_SF_BYTES), tx_bytes,
                                        mbar_full0_u32, mbar_empty0_u32, s_mbar.iterator, empty_parity,
                                        cp_a, cp_b_ef, ef_b, SA_SF_BYTES,
                                    )
                                    gSA_p = gSA_p + gSA_step
                                    gSB_p = gSB_p + gSB_step
                                    kp_1 = kp + cutlass.Int32(1)
                                    gA_k1 = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile, kp_1, g_a)), (None, None, 0)), 0, 2)
                                    gB_k1 = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, B_COLS, 1), (n_tile, kp_1, g)), (None, None, 0)), 0, 2)
                                    _issue_tma_stage_3d(
                                        tma_a, tma_b, sA_1, sB_1, gA_k1, gB_k1,
                                        sSF_base + cutlass.Uint32(SF_STAGE_BYTES), gSA_p, gSB_p, sa_bytes, sa_tail, cutlass.Uint32(SB_SF_BYTES), tx_bytes,
                                        mbar_full0_u32 + cutlass.Uint32(8), mbar_empty0_u32 + cutlass.Uint32(8), s_mbar.iterator + 1, empty_parity,
                                        cp_a, cp_b_ef, ef_b, SA_SF_BYTES,
                                    )
                                    gSA_p = gSA_p + gSA_step
                                    gSB_p = gSB_p + gSB_step
                                    empty_parity = empty_parity ^ cutlass.Int32(1)
                                    kp = kp + cutlass.Int32(2)
                            else:
                                while kp < num_kp:
                                    gA_tile = cute.group_modes(cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile, kp, g_a)), (None, None, 0)), 0, 2)
                                    gB_tile = cute.group_modes(cute.slice_(cute.local_tile(mB_tma, (BN, B_COLS, 1), (n_tile, kp, g)), (None, None, 0)), 0, 2)
                                    _dispatch_tma_stage_3d(
                                        stage, tma_a, tma_b, sA, sB, gA_tile, gB_tile,
                                        sSF_base, gSA_p, gSB_p, sa_bytes, sa_tail, cutlass.Uint32(SB_SF_BYTES), tx_bytes,
                                        mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity,
                                        cp_a, cp_b_ef, ef_b,
                                        STAGES, SA_SF_BYTES, SF_STAGE_BYTES,
                                    )
                                    gSA_p = gSA_p + gSA_step
                                    gSB_p = gSB_p + gSB_step
                                    stage = stage ^ cutlass.Int32(1)
                                    if stage == cutlass.Int32(0):
                                        empty_parity = empty_parity ^ cutlass.Int32(1)
                                    kp = kp + cutlass.Int32(1)
                        else:
                            while kp < num_kp:
                                gA_tile = cute.group_modes(
                                    cute.slice_(cute.local_tile(mA_tma, (BM, 128, 1), (m_tma_tile, kp, g_a)), (None, None, 0)),
                                    0, 2,
                                )
                                gB_tile = cute.group_modes(
                                    cute.slice_(cute.local_tile(mB_tma, (BN, B_COLS, 1), (n_tile, kp, g)), (None, None, 0)),
                                    0, 2,
                                )
                                _dispatch_tma_stage_3d(
                                    stage, tma_a, tma_b, sA, sB, gA_tile, gB_tile,
                                    sSF_base, gSA_p, gSB_p, sa_bytes, sa_tail, cutlass.Uint32(SB_SF_BYTES), tx_bytes,
                                    mbar_full0_u32, mbar_empty0_u32, s_mbar, empty_parity,
                                    cp_a, cp_b_ef, ef_b,
                                    STAGES, SA_SF_BYTES, SF_STAGE_BYTES,
                                )
                                gSA_p = gSA_p + gSA_step
                                gSB_p = gSB_p + gSB_step
                                stage = stage + cutlass.Int32(1)
                                if stage == cutlass.Int32(STAGES):
                                    stage = cutlass.Int32(0)
                                    empty_parity = empty_parity ^ cutlass.Int32(1)
                                kp = kp + cutlass.Int32(1)
                        tile_id = tile_id + gdim
        else:
            # --- Math Warps: WM_WARPS x 4 warp grid (4 warps Decode/Mid32, 8 warps PF64, 16 warps PF128w16) ---
            wm = cutlass.Int32(0)
            wn = warp_id
            m_w_base = cutlass.Int32(0)
            if cutlass.const_expr(WM_WARPS >= 2):
                wm = warp_id >> cutlass.Int32(2)
                wn = warp_id & cutlass.Int32(3)
                m_w_base = wm << cutlass.Int32(5)
            group = lane >> cutlass.Int32(2)    # 0..7
            tid = lane & cutlass.Int32(3)       # 0..3
            n_w_base = wn << cutlass.Int32(WN_SHIFT)

            a_row0 = m_w_base + (lane & cutlass.Int32(15))
            a_c0 = (lane >> cutlass.Int32(4)) ^ (a_row0 & cutlass.Int32(7))
            ldA_off0 = cutlass.Uint32((a_row0 << cutlass.Int32(7)) + (a_c0 << cutlass.Int32(4)))

            if cutlass.const_expr(NI == 2):
                b_row0 = n_w_base + (lane & cutlass.Int32(15))
            else:
                b_row0 = n_w_base + lane
            b_c0 = (b_row0 >> cutlass.Int32(1)) & cutlass.Int32(3)
            ldB_off0 = cutlass.Uint32((b_row0 << cutlass.Int32(6)) + (b_c0 << cutlass.Int32(4)))
            src_lo, src_hi, sel_pmt = _fp4_ldsm_constants(lane)

            la_row = m_w_base + group + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
            lb_row = n_w_base + group
            sSA_rel = cutlass.Uint32(la_row << cutlass.Int32(2))
            sSB_rel = cutlass.Uint32(SA_SF_BYTES + (lb_row << cutlass.Int32(2)))

            inter = N >> cutlass.Int32(1)
            num_kp_out = inter >> cutlass.Int32(7)
            D_base = cutlass.Uint64(D_u32.iterator.toint())

            # Pre-PDL-wait decode of tile 0 (masked_m / blk0 are grandparent-or-older)
            g = cutlass.Int32(0)
            m_tile_in_g = cutlass.Int32(0)
            n_tile = cutlass.Int32(0)
            rows_valid = cutlass.Int32(0)
            row_base = cutlass.Int64(0)
            if bidx < total_tiles:
                m_glob, n_tile = _decode_tile_id(bidx, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                rows_valid = masked_m[g]
                if rows_valid > max_rows:
                    rows_valid = max_rows
                row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)
                if is_compact != cutlass.Int32(0):
                    row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)

            if pdl == cutlass.Int32(2):
                pdl_wait_fence()
            if bidx >= total_tiles:
                if pdl != cutlass.Int32(0):
                    if tidx == cutlass.Int32(0):
                        pdl_launch_dependents_fence()

            acc = cute.make_rmem_tensor(cute.make_layout((MI, NI, 4), stride=(NI * 4, 4, 1)), cutlass.Float32)

            stage = cutlass.Int32(0)
            full_parity = cutlass.Int32(0)
            amax_buf = cutlass.Int32(0)
            tile_id = bidx
            while tile_id < total_tiles:
                if tile_id + gdim >= total_tiles:
                    if pdl != cutlass.Int32(0):
                        if tidx == cutlass.Int32(0):
                            pdl_launch_dependents_fence()
                m_tile_base = m_tile_in_g << cutlass.Int32(BM_SHIFT)
                n_tile_base = n_tile << cutlass.Int32(BN_SHIFT)

                acc.fill(0.0)

                kp = cutlass.Int32(0)
                if cutlass.const_expr(STAGES == 2):
                    if (num_kp & cutlass.Int32(1)) == cutlass.Int32(0):
                        while kp < num_kp:
                            mbarrier_wait_u32(mbar_full0_u32, full_parity)
                            _tma_dec_compute_bk128(
                                sA_base, sB_base, sSF_base,
                                ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                                acc, mbar_empty0_u32, MI, NI, src_lo, src_hi, sel_pmt,
                            )
                            mbarrier_wait_u32(mbar_full0_u32 + cutlass.Uint32(8), full_parity)
                            _tma_dec_compute_bk128(
                                sA_base + cutlass.Uint32(SA_STAGE_BYTES),
                                sB_base + cutlass.Uint32(SB_STAGE_BYTES),
                                sSF_base + cutlass.Uint32(SF_STAGE_BYTES),
                                ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                                acc, mbar_empty0_u32 + cutlass.Uint32(8), MI, NI, src_lo, src_hi, sel_pmt,
                            )
                            full_parity = full_parity ^ cutlass.Int32(1)
                            kp = kp + cutlass.Int32(2)
                    else:
                        while kp < num_kp:
                            st_u = cutlass.Uint32(stage)
                            mbar_f = mbar_full0_u32 + (st_u << cutlass.Uint32(3))
                            mbar_e = mbar_empty0_u32 + (st_u << cutlass.Uint32(3))
                            st_a = sA_base + st_u * cutlass.Uint32(SA_STAGE_BYTES)
                            st_b = sB_base + st_u * cutlass.Uint32(SB_STAGE_BYTES)
                            st_sf = sSF_base + st_u * cutlass.Uint32(SF_STAGE_BYTES)

                            mbarrier_wait_u32(mbar_f, full_parity)
                            _tma_dec_compute_bk128(
                                st_a, st_b, st_sf,
                                ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                                acc, mbar_e, MI, NI, src_lo, src_hi, sel_pmt,
                            )

                            stage = stage ^ cutlass.Int32(1)
                            if stage == cutlass.Int32(0):
                                full_parity = full_parity ^ cutlass.Int32(1)
                            kp = kp + cutlass.Int32(1)
                else:
                    while kp < num_kp:
                        st_u = cutlass.Uint32(stage)
                        mbar_f = mbar_full0_u32 + (st_u << cutlass.Uint32(3))
                        mbar_e = mbar_empty0_u32 + (st_u << cutlass.Uint32(3))
                        st_a = sA_base + st_u * cutlass.Uint32(SA_STAGE_BYTES)
                        st_b = sB_base + st_u * cutlass.Uint32(SB_STAGE_BYTES)
                        st_sf = sSF_base + st_u * cutlass.Uint32(SF_STAGE_BYTES)

                        mbarrier_wait_u32(mbar_f, full_parity)
                        _tma_dec_compute_bk128(
                            st_a, st_b, st_sf,
                            ldA_off0, ldB_off0, sSA_rel, sSB_rel,
                            acc, mbar_e, MI, NI, src_lo, src_hi, sel_pmt,
                        )

                        stage = stage + cutlass.Int32(1)
                        if stage == cutlass.Int32(STAGES):
                            stage = cutlass.Int32(0)
                            full_parity = full_parity ^ cutlass.Int32(1)
                        kp = kp + cutlass.Int32(1)

                # --- Epilogue (overlaps 100% with next tile's TMA loads in producer warp!) ---
                if cutlass.const_expr(EPI == 0 and BN == 64):
                    col_base = n_tile_base + n_w_base
                    for mi in cutlass.range_constexpr(MI):
                        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                        r_in1 = r_in0 + cutlass.Int32(8)
                        _store_bf16_row_stg64(
                            f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                            f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                            D_base, row_base, r_in0, rows_valid, N, col_base, tid,
                        )
                        _store_bf16_row_stg64(
                            f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                            f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                            D_base, row_base, r_in1, rows_valid, N, col_base, tid,
                        )

                if cutlass.const_expr(EPI == 0 and BN == 128):
                    col_base = n_tile_base + n_w_base
                    for mi in cutlass.range_constexpr(MI):
                        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                        r_in1 = r_in0 + cutlass.Int32(8)
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                            f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                            f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
                            f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
                            D_base, row_base, r_in0, rows_valid, N, col_base, tid,
                        )
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                            f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                            f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
                            f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
                            D_base, row_base, r_in1, rows_valid, N, col_base, tid,
                        )

                if cutlass.const_expr(EPI == 0 and BN == 256):
                    col_base = n_tile_base + n_w_base
                    col_base_hi = col_base + cutlass.Int32(32)
                    for mi in cutlass.range_constexpr(MI):
                        r_in0 = m_tile_base + m_w_base + cutlass.Int32(mi * 16) + group
                        r_in1 = r_in0 + cutlass.Int32(8)
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 0, 0], acc[mi, 0, 1]),
                            f32x2_to_bf16x2(acc[mi, 1, 0], acc[mi, 1, 1]),
                            f32x2_to_bf16x2(acc[mi, 2, 0], acc[mi, 2, 1]),
                            f32x2_to_bf16x2(acc[mi, 3, 0], acc[mi, 3, 1]),
                            D_base, row_base, r_in0, rows_valid, N, col_base, tid,
                        )
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 4, 0], acc[mi, 4, 1]),
                            f32x2_to_bf16x2(acc[mi, 5, 0], acc[mi, 5, 1]),
                            f32x2_to_bf16x2(acc[mi, 6, 0], acc[mi, 6, 1]),
                            f32x2_to_bf16x2(acc[mi, 7, 0], acc[mi, 7, 1]),
                            D_base, row_base, r_in0, rows_valid, N, col_base_hi, tid,
                        )
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 0, 2], acc[mi, 0, 3]),
                            f32x2_to_bf16x2(acc[mi, 1, 2], acc[mi, 1, 3]),
                            f32x2_to_bf16x2(acc[mi, 2, 2], acc[mi, 2, 3]),
                            f32x2_to_bf16x2(acc[mi, 3, 2], acc[mi, 3, 3]),
                            D_base, row_base, r_in1, rows_valid, N, col_base, tid,
                        )
                        _store_bf16_row_stg128(
                            f32x2_to_bf16x2(acc[mi, 4, 2], acc[mi, 4, 3]),
                            f32x2_to_bf16x2(acc[mi, 5, 2], acc[mi, 5, 3]),
                            f32x2_to_bf16x2(acc[mi, 6, 2], acc[mi, 6, 3]),
                            f32x2_to_bf16x2(acc[mi, 7, 2], acc[mi, 7, 3]),
                            D_base, row_base, r_in1, rows_valid, N, col_base_hi, tid,
                        )

                if cutlass.const_expr(EPI == 1):
                    s_amax_cur = s_amax_base
                    if cutlass.const_expr(BN != 256):
                        if amax_buf != cutlass.Int32(0):
                            s_amax_cur = s_amax_base + cutlass.Uint32(AMAX_BUF_BYTES)
                        amax_buf = amax_buf ^ cutlass.Int32(1)

                    sd_base = cutlass.Int64(g) * cutlass.Int64(num_kp_out) * cutlass.Int64(m_cap)
                    sd_stride = cutlass.Int64(m_cap)
                    if is_compact != cutlass.Int32(0):
                        sd_base = row_base
                        sd_stride = cutlass.Int64(act_rows)

                    if cutlass.const_expr(BN == 64):
                        # Decode SwiGLU: BM=16, BN=64 (double-buffered s_amax -> 1 barrier/tile!)
                        r_loc0 = group
                        r_loc1 = group + cutlass.Int32(8)
                        r_in0 = m_tile_base + r_loc0
                        r_in1 = m_tile_base + r_loc1

                        h0_a = _swiglu_f32(acc[0, 0, 0], acc[0, 0, 1])
                        h0_b = _swiglu_f32(acc[0, 1, 0], acc[0, 1, 1])
                        ax0 = fmax_f32(fabs_f32(h0_a), fabs_f32(h0_b))
                        ax0 = fmax_f32(ax0, shfl_bfly_f32(ax0, cutlass.Int32(2)))
                        ax0 = fmax_f32(ax0, shfl_bfly_f32(ax0, cutlass.Int32(1)))

                        h1_a = _swiglu_f32(acc[0, 0, 2], acc[0, 0, 3])
                        h1_b = _swiglu_f32(acc[0, 1, 2], acc[0, 1, 3])
                        ax1 = fmax_f32(fabs_f32(h1_a), fabs_f32(h1_b))
                        ax1 = fmax_f32(ax1, shfl_bfly_f32(ax1, cutlass.Int32(2)))
                        ax1 = fmax_f32(ax1, shfl_bfly_f32(ax1, cutlass.Int32(1)))

                        if tid == cutlass.Int32(0):
                            sts_f32(s_amax_cur + cutlass.Uint32(((wn << cutlass.Int32(4)) + r_loc0) << cutlass.Int32(2)), ax0)
                            sts_f32(s_amax_cur + cutlass.Uint32(((wn << cutlass.Int32(4)) + r_loc1) << cutlass.Int32(2)), ax1)
                        named_barrier_sync(1, 128)

                        amax0 = cutlass.Float32(0.0)
                        amax1 = cutlass.Float32(0.0)
                        for w_idx in cutlass.range_constexpr(4):
                            amax0 = fmax_f32(amax0, lds_f32(s_amax_cur + cutlass.Uint32((cutlass.Int32(w_idx * 16) + r_loc0) << cutlass.Int32(2))))
                            amax1 = fmax_f32(amax1, lds_f32(s_amax_cur + cutlass.Uint32((cutlass.Int32(w_idx * 16) + r_loc1) << cutlass.Int32(2))))
                        qs0, byte0, _ = e8m0_from_amax_ue8m0(amax0, allow_min_scale=True)
                        qs1, byte1, _ = e8m0_from_amax_ue8m0(amax1, allow_min_scale=True)

                        j_blk_u32 = (n_tile << cutlass.Int32(3)) + (wn << cutlass.Int32(1))
                        kp_out = n_tile >> cutlass.Int32(2)
                        byte_in_w = n_tile & cutlass.Int32(3)
                        base_lane = lane & cutlass.Int32(~3)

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
                        sync_warp()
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

                    if cutlass.const_expr(BN == 128 and MI == 1):
                        _swiglu_bn128_1mi_epilogue(
                            acc, s_amax_cur, D_u32, SD_u8, row_base, sd_base, sd_stride,
                            m_tile_base, rows_valid, n_tile_base, wn, inter, lane, group, tid,
                        )

                    if cutlass.const_expr(BN == 128 and MI == 2):
                        _swiglu_bn128_2mi_epilogue(
                            acc, 0, s_amax_cur, D_u32, SD_u8, row_base, sd_base, sd_stride,
                            m_tile_base, m_w_base, rows_valid, n_tile_base, wn, inter, lane, group, tid,
                            0, BM_SHIFT, MATH_THREADS,
                        )

                    if cutlass.const_expr(BN == 256 and MI == 2):
                        _swiglu_bn256_mi2_epilogue(
                            acc, D_u32, SD_u8, row_base, sd_base, sd_stride,
                            m_tile_base, m_w_base, rows_valid, n_tile, wn, inter, lane, group, tid,
                        )


                tile_id = tile_id + gdim
                if tile_id < total_tiles:
                    m_glob, n_tile = _decode_tile_id(tile_id, num_n_tiles, total_m_tiles, group_block, nt_pow2, nt_shift, nt_mask)
                    g, m_tile_in_g = _lookup_group_from_m_tile(s_tile_off, m_glob, num_groups, perm_stride)
                    rows_valid = masked_m[g]
                    if rows_valid > max_rows:
                        rows_valid = max_rows
                    row_base = cutlass.Int64(g) * cutlass.Int64(m_cap)
                    if is_compact != cutlass.Int32(0):
                        row_base = cutlass.Int64(blk0[g]) << cutlass.Int64(7)
    else:
        if pdl == cutlass.Int32(2):
            pdl_wait_fence()
        if pdl != cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                pdl_launch_dependents_fence()


@cute.jit
def _make_tma_layouts_2d(
    rows: cutlass.Constexpr[int],
    stages: cutlass.Constexpr[int],
    cols: cutlass.Constexpr[int] = 128,
):
    sw = cute.make_swizzle(2, 4, 3) if cutlass.const_expr(cols == 64) else cute.make_swizzle(3, 4, 3)
    s_atom = cute.make_composed_layout(sw, 0, cute.make_layout((rows, cols), stride=(cols, 1)))
    s_staged = cute.make_composed_layout(
        sw, 0, cute.make_layout((rows, cols, stages), stride=(cols, 1, rows * cols))
    )
    return s_atom, s_staged


@cute.kernel
def _moe_grouped_prefill_fp4_bf16_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
    COMPACT: cutlass.Constexpr[int],
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        0, COMPACT,
    )


@cute.kernel
def _moe_grouped_prefill_fp4_swiglu_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    pdl: cutlass.Int32,
    COMPACT: cutlass.Constexpr[int],
):
    _moe_grouped_prefill_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8,
        num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl,
        1, COMPACT,
    )


@cute.kernel
def _moe_grouped_3d_fp4_bf16_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    STAGES: cutlass.Constexpr[int], WM_WARPS: cutlass.Constexpr[int],
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, D_u32,
        SA_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        0, BM, BN, STAGES, WM_WARPS,
    )


@cute.kernel
def _moe_grouped_3d_fp4_swiglu_kernel(
    tma_a: cute.CopyAtom, mA_tma: cute.Tensor,
    tma_b: cute.CopyAtom, mB_tma: cute.Tensor,
    sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout,
    SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, pdl: cutlass.Int32,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    STAGES: cutlass.Constexpr[int], WM_WARPS: cutlass.Constexpr[int],
):
    _moe_grouped_tma_ws_body(
        tma_a, mA_tma, tma_b, mB_tma, sA_layout, sB_layout,
        SA_u32, SW_u32, masked_m, blk0, DQ_u32,
        SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
        1, BM, BN, STAGES, WM_WARPS,
    )


@cute.jit
def moe_grouped_masked_bf16_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(128, 3, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3, 64)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_prefill_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, masked_m, D_u32,
            num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl, 0,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)
    else:
        _moe_grouped_prefill_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, masked_m, D_u32,
            num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl, 0,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100)


@cute.jit
def moe_grouped_masked_swiglu_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, N: cutlass.Int32, K: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(128, 3, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3, 64)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_prefill_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, masked_m, DQ_u32, SD_u8,
            num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl, 0,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)
    else:
        _moe_grouped_prefill_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, masked_m, DQ_u32, SD_u8,
            num_groups, m_cap, m_cap, N, K, perm_stride, group_block, pdl, 0,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100)


@cute.jit
def moe_grouped_compact_bf16_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32, stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(128, 3, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3, 64)
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_prefill_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl, 1,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)
    else:
        _moe_grouped_prefill_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl, 1,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100)


@cute.jit
def moe_grouped_compact_swiglu_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, perm_stride: cutlass.Int32, group_block: cutlass.Int32,
    grid_x: cutlass.Int32, pdl: cutlass.Int32, stream: cuda.CUstream,
):
    sA_atom, sA_staged = _make_tma_layouts_2d(128, 3, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(128, 3, 64)
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_u8, sA_atom, (128, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (128, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_prefill_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl, 1,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)
    else:
        _moe_grouped_prefill_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, perm_stride, group_block, pdl, 1,
        ).launch(grid=[grid_x, 1, 1], block=[288, 1, 1], cluster=[1, 1, 1], stream=stream, use_pdl=False, min_blocks_per_mp=1, preferred_smem_carveout=100)


@cute.jit
def _launch_moe_3d_fp4_bf16(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    STAGES: cutlass.Constexpr[int], WM_WARPS: cutlass.Constexpr[int],
    MIN_BLOCKS: cutlass.Constexpr[int],
):
    sA_atom, sA_staged = _make_tma_layouts_2d(BM, STAGES, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(BN, STAGES, 64)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (BM, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (BN, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_3d_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
            BM, BN, STAGES, WM_WARPS,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128 * WM_WARPS + 32, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=MIN_BLOCKS,
            preferred_smem_carveout=100,
        )
    else:
        _moe_grouped_3d_fp4_bf16_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, D_u32,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
            BM, BN, STAGES, WM_WARPS,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128 * WM_WARPS + 32, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=MIN_BLOCKS,
            preferred_smem_carveout=100,
        )


@cute.jit
def _launch_moe_3d_fp4_swiglu(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
    BM: cutlass.Constexpr[int], BN: cutlass.Constexpr[int],
    STAGES: cutlass.Constexpr[int], WM_WARPS: cutlass.Constexpr[int],
    MIN_BLOCKS: cutlass.Constexpr[int],
):
    sA_atom, sA_staged = _make_tma_layouts_2d(BM, STAGES, 128)
    sB_atom, sB_staged = _make_tma_layouts_2d(BN, STAGES, 64)
    A_mkg = cute.make_tensor(A_u8.iterator, cute.select(A_u8.layout, mode=[1, 2, 0]))
    W_nkg = cute.make_tensor(W_u8.iterator, cute.select(W_u8.layout, mode=[1, 2, 0]))
    tma_a, mA_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), A_mkg, sA_atom, (BM, 128))
    tma_b, mB_tma = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), W_nkg, sB_atom, (BN, 64))
    if pdl != cutlass.Int32(0):
        _moe_grouped_3d_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
            BM, BN, STAGES, WM_WARPS,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128 * WM_WARPS + 32, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=MIN_BLOCKS,
            preferred_smem_carveout=100,
        )
    else:
        _moe_grouped_3d_fp4_swiglu_kernel(
            tma_a, mA_tma, tma_b, mB_tma, sA_staged, sB_staged,
            SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
            num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, pdl,
            BM, BN, STAGES, WM_WARPS,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[128 * WM_WARPS + 32, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=MIN_BLOCKS,
            preferred_smem_carveout=100,
        )


@cute.jit
def moe_grouped_bf16_decode_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_bf16(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        16, 64, 6, 1, 2,
    )


@cute.jit
def moe_grouped_swiglu_decode_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_swiglu(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        16, 64, 6, 1, 2,
    )


@cute.jit
def moe_grouped_bf16_dec16x128_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    # BM=16, BN=128, STAGES=4, ~47.8 KiB -> 2 CTAs/SM!
    _launch_moe_3d_fp4_bf16(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        16, 128, 4, 1, 2,
    )


@cute.jit
def moe_grouped_bf16_dec16x128s4_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    # BM=16, BN=128, STAGES=6, ~69.7 KiB -> deep 6-stage solo-CTA decode!
    _launch_moe_3d_fp4_bf16(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        16, 128, 6, 1, 1,
    )


@cute.jit
def moe_grouped_swiglu_dec16x128_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    # BM=16, BN=128, STAGES=4, ~48.3 KiB -> 2 CTAs/SM!
    _launch_moe_3d_fp4_swiglu(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        16, 128, 4, 1, 2,
    )


@cute.jit
def moe_grouped_bf16_pf64_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_bf16(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        64, 128, 4, 2, 1,
    )


@cute.jit
def moe_grouped_swiglu_pf64_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_swiglu(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        64, 128, 4, 2, 1,
    )


@cute.jit
def moe_grouped_bf16_pf64x256_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, D_u32: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_bf16(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, D_u32,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        64, 256, 3, 2, 1,
    )


@cute.jit
def moe_grouped_swiglu_pf64x256_sm120_fp4(
    A_u8: cute.Tensor, W_u8: cute.Tensor, SA_u32: cute.Tensor, SW_u32: cute.Tensor,
    masked_m: cute.Tensor, blk0: cute.Tensor, DQ_u32: cute.Tensor, SD_u8: cute.Tensor,
    num_groups: cutlass.Int32, m_cap: cutlass.Int32, act_rows: cutlass.Int32,
    N: cutlass.Int32, K: cutlass.Int32, is_compact: cutlass.Int32,
    perm_stride: cutlass.Int32, group_block: cutlass.Int32, grid_x: cutlass.Int32,
    pdl: cutlass.Int32, stream: cuda.CUstream,
):
    _launch_moe_3d_fp4_swiglu(
        A_u8, W_u8, SA_u32, SW_u32, masked_m, blk0, DQ_u32, SD_u8,
        num_groups, m_cap, act_rows, N, K, is_compact, perm_stride, group_block, grid_x, pdl, stream,
        64, 256, 3, 2, 1,
    )
