"""SM120 (RTX 5090 / sm_120a) CuTe-DSL MXFP8 paged-KV ragged prefill/extend kernels (Round 2).

AOT-compiled to .o/.cubin with --enable-tvm-ffi and use_tvm_ffi_env_stream=True.
Supports head_dim D in {32, 64, 128, 256}, arbitrary page_size % 32 == 0, native GQA,
ragged Q via qo_indptr + work_units, per-row exact UE8M0 Q scales, global UE8M0 K channel
scales (hardware block-scaled QK MMA), plain FP8 PV MMA with per-channel FP32 V scale
epilogue, and causal extend masking with kv_offset_history.

Round-2 SM120 optimizations (100% lossless):
  - Row-major rmem fragment layouts (stride=(4, 1))
  - Outer-kb QK MMA ordering (eliminates accumulator RAW hazards & maximizes A-frag reuse)
  - Hoisted thread-specific K/V pool bases, strides, and paged_kv_indices pointer + 32-bit SMEM ring
  - True warp-uniform branch skip on pv_acc rescale (prevents ptxas if-conversion of 64/128 FMULs)
  - 2-stage 1-barrier/tile pipeline for D=256 doubling occupancy from 1 -> 2 CTAs/SM (48 KiB smem)
  - Reverse causal work-unit order (longest tiles first) + cluster=[1, 1, 1] GPC spreading

Never add `from __future__ import annotations` in this module.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import ldmatrix_x4, ldg32_nc
from kernels.common.mma_sm120 import (
    ex2_approx_f32,
    f32x2_to_bf16x2,
    mma_m16n8k32_fp8_f32,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import (
    add_rn_f32x2,
    byte_perm,
    div_rn_f32,
    fma_rn_f32x2,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32x2,
    shfl_bfly_f32,
    u32_as_float,
)
from kernels.common.sync import (
    pdl_launch_dependents_fence,
    pdl_wait_fence,
)

_BR = 64
_BC = 32
_NUM_WARPS = 4
_THREADS = _NUM_WARPS * 32
_P_EXP_BIAS_F32 = 8.0


@dsl_user_op
def _cp_async_cg_16_u32(smem_addr: cutlass.Uint32, gmem_addr: cutlass.Uint64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _zero_shared_16_u32(smem_addr: cutlass.Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "st.shared.v4.u32 [$0], {0, 0, 0, 0};",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_nc_u8(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u16 t;\n"
        "  ld.global.nc.u8 t, [$1];\n"
        "  cvt.u32.u16 $0, t;\n"
        "}",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _ldg_nc_u16(gmem_addr: cutlass.Uint64, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Uint64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .u16 t;\n"
        "  ld.global.nc.u16 t, [$1];\n"
        "  cvt.u32.u16 $0, t;\n"
        "}",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _no_ifcvt_fence(*, loc=None, ip=None):
    """Non-predicable CTA fence preventing ptxas from if-converting warp-uniform skip branches."""
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.cta;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _warp_any_gt(a: cutlass.Int32, b: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """Warp-uniform vote.sync.any(a > b) proving warp uniformity to ptxas (eliminates BRA.DIV stubs)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(a).ir_value(loc=loc, ip=ip),
            cutlass.Int32(b).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p, p_any;\n"
        "  setp.gt.s32 p, $1, $2;\n"
        "  vote.sync.any.pred p_any, p, 0xffffffff;\n"
        "  selp.s32 $0, 1, 0, p_any;\n"
        "}",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.jit
def _swizzle_off(r: cutlass.Int32, c: cutlass.Int32, cols: cutlass.Constexpr[int]) -> cutlass.Int32:
    if cutlass.const_expr(cols == 32):
        return ((r << cutlass.Int32(5)) + c) ^ (((r >> cutlass.Int32(2)) & cutlass.Int32(1)) << cutlass.Int32(4))
    if cutlass.const_expr(cols == 64):
        return ((r << cutlass.Int32(6)) + c) ^ (((r >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4))
    if cutlass.const_expr(cols == 128):
        return ((r << cutlass.Int32(7)) + c) ^ ((r & cutlass.Int32(7)) << cutlass.Int32(4))
    return ((r << cutlass.Int32(8)) + c) ^ ((r & cutlass.Int32(7)) << cutlass.Int32(4))


@dsl_user_op
def _shfl_idx_u32_sync(val: cutlass.Uint32, src_lane: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip),
        ],
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(res)


@dsl_user_op
def _warp_any_ne_one_pair(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Int32:
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred pa, pb, pab, p_any;\n"
        "  setp.neu.f32 pa, $1, 0f3F800000;\n"
        "  setp.neu.f32 pb, $2, 0f3F800000;\n"
        "  or.pred pab, pa, pb;\n"
        "  vote.sync.any.pred p_any, pab, 0xffffffff;\n"
        "  selp.s32 $0, 1, 0, p_any;\n"
        "}",
        "=r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


@cute.jit
def _pack_p_reg_to_a(
    u01_lo: cutlass.Uint32,
    u01_hi: cutlass.Uint32,
    u23_lo: cutlass.Uint32,
    u23_hi: cutlass.Uint32,
    lane: cutlass.Int32,
):
    tid_g = lane & cutlass.Int32(3)
    p_s0 = (lane & cutlass.Int32(28)) + ((tid_g & cutlass.Int32(1)) << cutlass.Int32(1))
    p_s1 = p_s0 + cutlass.Int32(1)
    p_sel = cutlass.Uint32(0x5410) + cutlass.Uint32((tid_g >> cutlass.Int32(1)) * cutlass.Int32(0x2222))
    a0 = byte_perm(_shfl_idx_u32_sync(u01_lo, p_s0), _shfl_idx_u32_sync(u01_lo, p_s1), p_sel)
    a1 = byte_perm(_shfl_idx_u32_sync(u01_hi, p_s0), _shfl_idx_u32_sync(u01_hi, p_s1), p_sel)
    a2 = byte_perm(_shfl_idx_u32_sync(u23_lo, p_s0), _shfl_idx_u32_sync(u23_lo, p_s1), p_sel)
    a3 = byte_perm(_shfl_idx_u32_sync(u23_hi, p_s0), _shfl_idx_u32_sync(u23_hi, p_s1), p_sel)
    return a0, a1, a2, a3


@cute.jit
def _issue_paged_kv_stage_ptrs(
    k_dst0: cutlass.Uint32,
    v_dst0: cutlass.Uint32,
    k_thread_base: cutlass.Uint64,
    v_thread_base: cutlass.Uint64,
    kv_idx_base: cutlass.Uint64,
    kv_stride: cutlass.Int64,
    k_page_stride: cutlass.Int64,
    v_page_stride: cutlass.Int64,
    k_src_step: cutlass.Uint64,
    v_src_step: cutlass.Uint64,
    tidx: cutlass.Int32,
    page_outer: cutlass.Int32,
    page_inner: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
):
    k_ops = (_BC * head_dim) // 16
    v_ops = (head_dim * _BC) // 16

    page_idx = cutlass.Int32(ldg32_nc(kv_idx_base + cutlass.Uint64(cutlass.Int64(page_outer) << cutlass.Int64(2))))

    k_src = k_thread_base + cutlass.Uint64(
        cutlass.Int64(page_idx) * k_page_stride + cutlass.Int64(page_inner) * kv_stride
    )
    k_dst = k_dst0
    if cutlass.const_expr(k_ops < _THREADS):
        if tidx < cutlass.Int32(k_ops):
            _cp_async_cg_16_u32(k_dst, k_src)
    else:
        k_iters = k_ops // _THREADS
        for _ in cutlass.range_constexpr(k_iters):
            _cp_async_cg_16_u32(k_dst, k_src)
            k_dst = k_dst + cutlass.Uint32(2048)
            k_src = k_src + k_src_step

    v_src = v_thread_base + cutlass.Uint64(
        cutlass.Int64(page_idx) * v_page_stride + cutlass.Int64(page_inner)
    )
    v_dst = v_dst0
    if cutlass.const_expr(v_ops < _THREADS):
        if tidx < cutlass.Int32(v_ops):
            _cp_async_cg_16_u32(v_dst, v_src)
    else:
        v_iters = v_ops // _THREADS
        for _ in cutlass.range_constexpr(v_iters):
            _cp_async_cg_16_u32(v_dst, v_src)
            v_dst = v_dst + cutlass.Uint32(2048)
            v_src = v_src + v_src_step


@cute.kernel
def _mxfp8_attn_paged_kernel(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    qo_indptr: cute.Tensor,
    paged_kv_indices: cute.Tensor,
    paged_kv_indptr: cute.Tensor,
    paged_kv_last_page_len: cute.Tensor,
    work_units: cute.Tensor,
    O_u32: cute.Tensor,
    total_work: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    causal: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    pdl: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
    stages: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    pdl_wait_fence()

    n_kblk = head_dim // 32
    n_qk_tiles = _BC // 8
    n_qk_pairs = n_qk_tiles // 2
    n_pv_tiles = head_dim // 8
    n_pv_pairs = n_pv_tiles // 2
    n_scale_words = (n_kblk + 3) // 4
    stage_k_bytes = _BC * head_dim
    stage_v_bytes = head_dim * _BC
    use_smem_q = head_dim == 256

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    row = lane >> cutlass.Int32(2)
    tid_g = lane & cutlass.Int32(3)

    # Zero-SMEM P:
    # D=32: 6 KiB; D=64: 12 KiB; D=128: 24 KiB (3 CTAs/SM);
    # D=256: stages=2 + 16 KiB s_Q -> 48 KiB (2 CTAs/SM!).
    smem = cutlass.utils.SmemAllocator()
    s_K = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((stages * stage_k_bytes,)), byte_alignment=1024)
    s_V = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((stages * stage_v_bytes,)), byte_alignment=1024)
    s_Q = s_K
    if cutlass.const_expr(use_smem_q):
        s_Q = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((_BR * head_dim,)), byte_alignment=1024)

    s_K_base = cutlass.Uint32(s_K.iterator.toint())
    s_V_base = cutlass.Uint32(s_V.iterator.toint())
    s_Q_base = cutlass.Uint32(s_Q.iterator.toint())
    v_k_delta = s_V_base - s_K_base

    # Loop-invariant ldmatrix.x4 coordinates
    b_r16 = (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
    b_c32 = (lane & cutlass.Int32(8)) << cutlass.Int32(1)
    k_base0 = _swizzle_off(b_r16, b_c32, head_dim)
    v_base0 = _swizzle_off(b_r16, b_c32, _BC)

    # Loop-invariant cp.async thread coordinates & SMEM offsets
    k_chunks_per_row = head_dim // 16
    v_chunks_per_row = _BC // 16
    k_s0 = tidx // cutlass.Int32(k_chunks_per_row)
    k_d0 = (tidx & cutlass.Int32(k_chunks_per_row - 1)) << cutlass.Int32(4)
    k_dst_rel = cutlass.Uint32(_swizzle_off(k_s0, k_d0, head_dim))
    v_d0 = tidx // cutlass.Int32(v_chunks_per_row)
    v_s0 = (tidx & cutlass.Int32(v_chunks_per_row - 1)) << cutlass.Int32(4)
    v_dst_rel = cutlass.Uint32(_swizzle_off(v_d0, v_s0, _BC))

    k_s_step = _THREADS // k_chunks_per_row
    v_d_step = _THREADS // v_chunks_per_row

    kv_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(head_dim)
    k_page_stride = cutlass.Int64(page_size) * kv_stride
    k_src_step = cutlass.Uint64(cutlass.Int64(k_s_step) * kv_stride)
    v_d_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(page_size)
    v_page_stride = cutlass.Int64(head_dim) * v_d_stride
    v_src_step = cutlass.Uint64(cutlass.Int64(v_d_step) * v_d_stride)

    K_pool_base = cutlass.Uint64(K_pool_u8.iterator.toint())
    V_pool_base = cutlass.Uint64(V_pool_u8.iterator.toint())
    Q_gmem_base = cutlass.Uint64(Q_u32.iterator.toint())
    Qs_gmem_base = cutlass.Uint64(Qs_u8.iterator.toint())
    Ksc_gmem_base = cutlass.Uint64(K_chan_scale_u8.iterator.toint())
    kv_indices_gmem = cutlass.Uint64(paged_kv_indices.iterator.toint())

    gqa_group = num_q_heads // num_kv_heads
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))

    # Row-major rmem layouts (stride=(4, 1))
    qfrag_k = 1 if use_smem_q else n_kblk
    qfrag = cute.make_rmem_tensor(cute.make_layout((qfrag_k, 4), stride=(4, 1)), cutlass.Uint32)
    qs_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    ks_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    s_frag = cute.make_rmem_tensor(cute.make_layout((n_qk_tiles, 4), stride=(4, 1)), cutlass.Float32)
    pv_acc = cute.make_rmem_tensor(cute.make_layout((n_pv_tiles, 4), stride=(4, 1)), cutlass.Float32)

    q_ldm_base0 = cutlass.Uint32(0)
    if cutlass.const_expr(use_smem_q):
        q_ldm_row = (warp << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
        q_ldm_base0 = cutlass.Uint32(_swizzle_off(q_ldm_row, lane & cutlass.Int32(16), head_dim))

    wu = bidx
    while wu < total_work:
        # Reverse order for causal so longest causal tiles launch first (LPT tail balance)
        wu_eff = wu
        if causal != cutlass.Int32(0):
            wu_eff = (total_work - cutlass.Int32(1)) - wu
        wu3 = wu_eff * cutlass.Int32(3)
        b = work_units[wu3]
        h = work_units[wu3 + cutlass.Int32(1)]
        q_tile_b = work_units[wu3 + cutlass.Int32(2)]
        h_kv = h // gqa_group

        q_lo = qo_indptr[b]
        q_hi = qo_indptr[b + cutlass.Int32(1)]
        q_seq_len = q_hi - q_lo

        kv_page_lo = paged_kv_indptr[b]
        kv_page_hi = paged_kv_indptr[b + cutlass.Int32(1)]
        kv_n_pages = kv_page_hi - kv_page_lo
        kv_last_len = paged_kv_last_page_len[b]
        kv_seq_len = cutlass.Int32(0)
        if kv_n_pages > cutlass.Int32(0):
            kv_seq_len = (kv_n_pages - cutlass.Int32(1)) * page_size + kv_last_len
        kv_offset_history = kv_seq_len - q_seq_len

        q_cta_base_b = q_tile_b << cutlass.Int32(6)
        q_row_base_b = q_cta_base_b + (warp << cutlass.Int32(4))
        q_row_lo_b = q_row_base_b + row
        q_row_hi_b = q_row_lo_b + cutlass.Int32(8)

        # Load ragged Q (register-resident for D<=128, swizzled smem for D=256)
        if cutlass.const_expr(use_smem_q):
            q_byte_stride = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim)
            Q_cta_addr = Q_gmem_base + cutlass.Uint64(
                cutlass.Int64(q_lo + q_cta_base_b) * q_byte_stride + cutlass.Int64(h * cutlass.Int32(head_dim))
            )
            q_ops = (_BR * head_dim) // 16
            q_chunks = head_dim // 16
            q_r_step = _THREADS // q_chunks
            q_iters = q_ops // _THREADS
            qr0 = tidx // cutlass.Int32(q_chunks)
            qc0 = (tidx & cutlass.Int32(q_chunks - 1)) << cutlass.Int32(4)
            q_dst_p = s_Q_base + cutlass.Uint32(_swizzle_off(qr0, qc0, head_dim))
            q_src_p = Q_cta_addr + cutlass.Uint64(cutlass.Int64(qr0) * q_byte_stride + cutlass.Int64(qc0))
            q_src_step = cutlass.Uint64(cutlass.Int64(q_r_step) * q_byte_stride)
            for qi in cutlass.range_constexpr(q_iters):
                qr = qr0 + cutlass.Int32(qi * q_r_step)
                if q_cta_base_b + qr < q_seq_len:
                    _cp_async_cg_16_u32(q_dst_p, q_src_p)
                else:
                    _zero_shared_16_u32(q_dst_p)
                q_dst_p = q_dst_p + cutlass.Uint32(2048)
                q_src_p = q_src_p + q_src_step
        else:
            q_row_stride_u32 = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 4)
            Q_base_u32 = cutlass.Int64(q_lo + q_row_base_b) * q_row_stride_u32 + cutlass.Int64(h * cutlass.Int32(head_dim // 4))
            q_r0_off = Q_base_u32 + cutlass.Int64(row) * q_row_stride_u32
            q_r8_off = Q_base_u32 + cutlass.Int64(row + cutlass.Int32(8)) * q_row_stride_u32
            for kb in cutlass.range_constexpr(n_kblk):
                k4_lo = cutlass.Int64(kb * 8) + cutlass.Int64(tid_g)
                k4_hi = k4_lo + cutlass.Int64(4)
                q0 = cutlass.Uint32(0)
                q2 = cutlass.Uint32(0)
                if q_row_lo_b < q_seq_len:
                    q0 = Q_u32[q_r0_off + k4_lo]
                    q2 = Q_u32[q_r0_off + k4_hi]
                q1 = cutlass.Uint32(0)
                q3 = cutlass.Uint32(0)
                if q_row_hi_b < q_seq_len:
                    q1 = Q_u32[q_r8_off + k4_lo]
                    q3 = Q_u32[q_r8_off + k4_hi]
                qfrag[kb, 0] = q0
                qfrag[kb, 1] = q1
                qfrag[kb, 2] = q2
                qfrag[kb, 3] = q3

        # Per-row exact Q UE8M0 scale: SM120 sfa lane l supplies row (row + 8*(lane & 1))
        q_row_sa_b = q_row_base_b + row + ((lane & cutlass.Int32(1)) << cutlass.Int32(3))
        if q_row_sa_b < q_seq_len:
            qs_tile = (q_lo + q_row_sa_b) >> cutlass.Int32(4)
            Qs_addr = Qs_gmem_base + cutlass.Uint64(
                (cutlass.Int64(qs_tile) * cutlass.Int64(num_q_heads) + cutlass.Int64(h)) * cutlass.Int64(n_kblk)
            )
            if cutlass.const_expr(head_dim == 32):
                qs_w[0] = _ldg_nc_u8(Qs_addr)
            elif cutlass.const_expr(head_dim == 64):
                qs_w[0] = _ldg_nc_u16(Qs_addr)
            elif cutlass.const_expr(head_dim == 128):
                qs_w[0] = ldg32_nc(Qs_addr)
            else:
                qs_w[0] = ldg32_nc(Qs_addr)
                qs_w[1] = ldg32_nc(Qs_addr + cutlass.Uint64(4))
        else:
            for sw in cutlass.range_constexpr(n_scale_words):
                qs_w[sw] = cutlass.Uint32(0x7F7F7F7F)

        # Global K channel scales (UE8M0, vectorized)
        Ksc_addr = Ksc_gmem_base + cutlass.Uint64(cutlass.Int64(h_kv) * cutlass.Int64(n_kblk))
        if cutlass.const_expr(head_dim == 32):
            ks_w[0] = _ldg_nc_u8(Ksc_addr)
        elif cutlass.const_expr(head_dim == 64):
            ks_w[0] = _ldg_nc_u16(Ksc_addr)
        elif cutlass.const_expr(head_dim == 128):
            ks_w[0] = ldg32_nc(Ksc_addr)
        else:
            ks_w[0] = ldg32_nc(Ksc_addr)
            ks_w[1] = ldg32_nc(Ksc_addr + cutlass.Uint64(4))

        # Hoisted per-work-unit K/V pool thread bases + paged_kv_indices slice base
        k_thread_base = K_pool_base + cutlass.Uint64(
            cutlass.Int64(h_kv * cutlass.Int32(head_dim)) + cutlass.Int64(k_s0) * kv_stride + cutlass.Int64(k_d0)
        )
        v_thread_base = V_pool_base + cutlass.Uint64(
            cutlass.Int64(h_kv) * cutlass.Int64(page_size) + cutlass.Int64(v_d0) * v_d_stride + cutlass.Int64(v_s0)
        )
        kv_idx_base = kv_indices_gmem + cutlass.Uint64(cutlass.Int64(kv_page_lo) << cutlass.Int64(2))

        # Unified per-row inclusive max KV column limit + warp-uniform interior-tile bound
        k_max_lo = kv_seq_len - cutlass.Int32(1)
        k_max_hi = kv_seq_len - cutlass.Int32(1)
        k_max_warp_min = kv_seq_len - cutlass.Int32(1)
        if causal != cutlass.Int32(0):
            q_abs_lo = kv_offset_history + q_row_lo_b
            q_abs_hi = kv_offset_history + q_row_hi_b
            q_abs_warp0 = kv_offset_history + q_row_base_b
            if q_abs_lo < k_max_lo:
                k_max_lo = q_abs_lo
            if q_abs_hi < k_max_hi:
                k_max_hi = q_abs_hi
            if q_abs_warp0 < k_max_warp_min:
                k_max_warp_min = q_abs_warp0
        if q_row_lo_b >= q_seq_len:
            k_max_lo = cutlass.Int32(-1)
        if q_row_hi_b >= q_seq_len:
            k_max_hi = cutlass.Int32(-1)
        if q_row_base_b + cutlass.Int32(15) >= q_seq_len:
            k_max_warp_min = cutlass.Int32(-1)

        m_lo = neg_inf
        m_hi = neg_inf
        l_lo = cutlass.Float32(0.0)
        l_hi = cutlass.Float32(0.0)
        for nt in cutlass.range_constexpr(n_pv_tiles):
            pv_acc[nt, 0] = cutlass.Float32(0.0)
            pv_acc[nt, 1] = cutlass.Float32(0.0)
            pv_acc[nt, 2] = cutlass.Float32(0.0)
            pv_acc[nt, 3] = cutlass.Float32(0.0)

        n_kv_tiles = cutlass.Int32(0)
        if kv_seq_len > cutlass.Int32(0):
            n_kv_tiles = (kv_seq_len + cutlass.Int32(_BC - 1)) >> cutlass.Int32(5)
        if causal != cutlass.Int32(0):
            q_row_max_global = kv_offset_history + q_cta_base_b + cutlass.Int32(_BR - 1)
            if q_row_max_global < cutlass.Int32(0):
                n_kv_tiles = cutlass.Int32(0)
            else:
                n_eff = (q_row_max_global >> cutlass.Int32(5)) + cutlass.Int32(1)
                if n_eff < n_kv_tiles:
                    n_kv_tiles = n_eff

        # 32-bit SMEM stage ring bases (s_V = s_K + v_k_delta saves 3 regs) + division-free page cursor
        k_st_cur = s_K_base
        k_st_nxt = s_K_base + cutlass.Uint32(stage_k_bytes)
        k_st_pf = s_K_base + cutlass.Uint32(2 * stage_k_bytes)

        pf_page = cutlass.Int32(0)
        pf_in_page = cutlass.Int32(0)
        if cutlass.const_expr(stages == 2):
            # D=256 2-stage prologue: fuse s_Q + tile 0 into 1 single wait+barrier
            if n_kv_tiles > cutlass.Int32(0):
                _issue_paged_kv_stage_ptrs(
                    k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                    k_thread_base, v_thread_base, kv_idx_base,
                    kv_stride, k_page_stride, v_page_stride, k_src_step, v_src_step,
                    tidx, pf_page, pf_in_page, head_dim,
                )
                pf_in_page = pf_in_page + cutlass.Int32(_BC)
                if pf_in_page == page_size:
                    pf_in_page = cutlass.Int32(0)
                    pf_page = pf_page + cutlass.Int32(1)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
        else:
            if cutlass.const_expr(use_smem_q):
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
            if n_kv_tiles > cutlass.Int32(0):
                _issue_paged_kv_stage_ptrs(
                    k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                    k_thread_base, v_thread_base, kv_idx_base,
                    kv_stride, k_page_stride, v_page_stride, k_src_step, v_src_step,
                    tidx, pf_page, pf_in_page, head_dim,
                )
                cute.arch.cp_async_commit_group()
                pf_in_page = pf_in_page + cutlass.Int32(_BC)
                if pf_in_page == page_size:
                    pf_in_page = cutlass.Int32(0)
                    pf_page = pf_page + cutlass.Int32(1)

                if cutlass.Int32(1) < n_kv_tiles:
                    _issue_paged_kv_stage_ptrs(
                        k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, kv_idx_base,
                        kv_stride, k_page_stride, v_page_stride, k_src_step, v_src_step,
                        tidx, pf_page, pf_in_page, head_dim,
                    )
                    pf_in_page = pf_in_page + cutlass.Int32(_BC)
                    if pf_in_page == page_size:
                        pf_in_page = cutlass.Int32(0)
                        pf_page = pf_page + cutlass.Int32(1)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
                cute.arch.barrier()

        kv_tile = cutlass.Int32(0)
        while kv_tile < n_kv_tiles:
            if cutlass.const_expr(stages == 2):
                if kv_tile + cutlass.Int32(1) < n_kv_tiles:
                    _issue_paged_kv_stage_ptrs(
                        k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, kv_idx_base,
                        kv_stride, k_page_stride, v_page_stride, k_src_step, v_src_step,
                        tidx, pf_page, pf_in_page, head_dim,
                    )
                    pf_in_page = pf_in_page + cutlass.Int32(_BC)
                    if pf_in_page == page_size:
                        pf_in_page = cutlass.Int32(0)
                        pf_page = pf_page + cutlass.Int32(1)
                cute.arch.cp_async_commit_group()
            else:
                if kv_tile + cutlass.Int32(2) < n_kv_tiles:
                    _issue_paged_kv_stage_ptrs(
                        k_st_pf + k_dst_rel, k_st_pf + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, kv_idx_base,
                        kv_stride, k_page_stride, v_page_stride, k_src_step, v_src_step,
                        tidx, pf_page, pf_in_page, head_dim,
                    )
                    pf_in_page = pf_in_page + cutlass.Int32(_BC)
                    if pf_in_page == page_size:
                        pf_in_page = cutlass.Int32(0)
                        pf_page = pf_page + cutlass.Int32(1)
                cute.arch.cp_async_commit_group()

            # QK with OUTER-kb, INNER-np ordering (eliminates RAW accumulator hazards)
            if cutlass.const_expr(use_smem_q):
                for kb in cutlass.range_constexpr(n_kblk):
                    q_off_kb = s_Q_base + (q_ldm_base0 ^ cutlass.Uint32((kb & 3) << 5)) + cutlass.Uint32((kb >> 2) * 128)
                    qa0, qa1, qa2, qa3 = ldmatrix_x4(q_off_kb)
                    k_off_kb = k_st_cur + cutlass.Uint32((k_base0 ^ cutlass.Int32((kb & 3) << 5)) + (kb >> 2) * 128)
                    for np in cutlass.range_constexpr(n_qk_pairs):
                        b00, b01, b10, b11 = ldmatrix_x4(k_off_kb + cutlass.Uint32(np * 16 * head_dim))
                        nt0 = np * 2
                        nt1 = nt0 + 1
                        if cutlass.const_expr(kb == 0):
                            z0 = cutlass.Float32(0.0)
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qs_w[0], ks_w[0],
                                0, 0,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qs_w[0], ks_w[0],
                                0, 0,
                            )
                        else:
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3],
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qs_w[kb // 4], ks_w[kb // 4],
                                kb & 3, kb & 3,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3],
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qs_w[kb // 4], ks_w[kb // 4],
                                kb & 3, kb & 3,
                            )
            else:
                for kb in cutlass.range_constexpr(n_kblk):
                    k_off_kb = k_st_cur + cutlass.Uint32(k_base0 ^ cutlass.Int32((kb & 3) << 5))
                    qa0 = qfrag[kb, 0]
                    qa1 = qfrag[kb, 1]
                    qa2 = qfrag[kb, 2]
                    qa3 = qfrag[kb, 3]
                    qsw = qs_w[kb // 4]
                    ksw = ks_w[kb // 4]
                    for np in cutlass.range_constexpr(n_qk_pairs):
                        b00, b01, b10, b11 = ldmatrix_x4(k_off_kb + cutlass.Uint32(np * 16 * head_dim))
                        nt0 = np * 2
                        nt1 = nt0 + 1
                        if cutlass.const_expr(kb == 0):
                            z0 = cutlass.Float32(0.0)
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qsw, ksw,
                                0, 0,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qsw, ksw,
                                0, 0,
                            )
                        else:
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3],
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qsw, ksw,
                                kb & 3, kb & 3,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3],
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qsw, ksw,
                                kb & 3, kb & 3,
                            )

            # True warp-uniform branch skip of mask comparisons on all interior KV tiles (zero BRA.DIV)
            kv_col_start = kv_tile << cutlass.Int32(5)
            if _warp_any_gt(kv_col_start + cutlass.Int32(_BC - 1), k_max_warp_min) != cutlass.Int32(0):
                _no_ifcvt_fence()
                kc_base = kv_col_start + (tid_g << cutlass.Int32(1))
                for nt in cutlass.range_constexpr(n_qk_tiles):
                    kc0 = kc_base + cutlass.Int32(nt * 8)
                    kc1 = kc0 + cutlass.Int32(1)
                    if kc0 > k_max_lo:
                        s_frag[nt, 0] = neg_inf
                    if kc1 > k_max_lo:
                        s_frag[nt, 1] = neg_inf
                    if kc0 > k_max_hi:
                        s_frag[nt, 2] = neg_inf
                    if kc1 > k_max_hi:
                        s_frag[nt, 3] = neg_inf

            # Online softmax: deferred scale + exponent-folded x256 + true branch rescale skip
            lmax_lo = neg_inf
            lmax_hi = neg_inf
            for nt in cutlass.range_constexpr(n_qk_tiles):
                lmax_lo = fmax_f32(lmax_lo, fmax_f32(s_frag[nt, 0], s_frag[nt, 1]))
                lmax_hi = fmax_f32(lmax_hi, fmax_f32(s_frag[nt, 2], s_frag[nt, 3]))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(2)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(2)))
            lmax_lo = fmax_f32(lmax_lo, shfl_bfly_f32(lmax_lo, cutlass.Int32(1)))
            lmax_hi = fmax_f32(lmax_hi, shfl_bfly_f32(lmax_hi, cutlass.Int32(1)))

            new_max_lo = fmax_f32(m_lo, lmax_lo)
            new_max_hi = fmax_f32(m_hi, lmax_hi)

            alpha_lo = cutlass.Float32(1.0)
            if m_lo != neg_inf and new_max_lo > m_lo:
                alpha_lo = ex2_approx_f32((m_lo - new_max_lo) * softmax_scale_log2)
            alpha_hi = cutlass.Float32(1.0)
            if m_hi != neg_inf and new_max_hi > m_hi:
                alpha_hi = ex2_approx_f32((m_hi - new_max_hi) * softmax_scale_log2)

            m_bias_lo = cutlass.Float32(0.0)
            if new_max_lo != neg_inf:
                m_bias_lo = cutlass.Float32(_P_EXP_BIAS_F32) - new_max_lo * softmax_scale_log2
            m_bias_hi = cutlass.Float32(0.0)
            if new_max_hi != neg_inf:
                m_bias_hi = cutlass.Float32(_P_EXP_BIAS_F32) - new_max_hi * softmax_scale_log2

            m_lo = new_max_lo
            m_hi = new_max_hi

            if _warp_any_ne_one_pair(alpha_lo, alpha_hi) != cutlass.Int32(0):
                _no_ifcvt_fence()
                l_lo = l_lo * alpha_lo
                l_hi = l_hi * alpha_hi
                for nt in cutlass.range_constexpr(n_pv_tiles):
                    pv_acc[nt, 0], pv_acc[nt, 1] = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], alpha_lo, alpha_lo)
                    pv_acc[nt, 2], pv_acc[nt, 3] = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], alpha_hi, alpha_hi)

            e00, e01 = fma_rn_f32x2(s_frag[0, 0], s_frag[0, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
            e02, e03 = fma_rn_f32x2(s_frag[0, 2], s_frag[0, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
            p00 = ex2_approx_f32(e00)
            p01 = ex2_approx_f32(e01)
            p02 = ex2_approx_f32(e02)
            p03 = ex2_approx_f32(e03)

            e10, e11 = fma_rn_f32x2(s_frag[1, 0], s_frag[1, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
            e12, e13 = fma_rn_f32x2(s_frag[1, 2], s_frag[1, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
            p10 = ex2_approx_f32(e10)
            p11 = ex2_approx_f32(e11)
            p12 = ex2_approx_f32(e12)
            p13 = ex2_approx_f32(e13)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(p00, p01, p10, p11)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(p02, p03, p12, p13)
            u01_lo = fp8x4_from_floats(p00, p01, p10, p11)
            u01_hi = fp8x4_from_floats(p02, p03, p12, p13)

            e20, e21 = fma_rn_f32x2(s_frag[2, 0], s_frag[2, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
            e22, e23 = fma_rn_f32x2(s_frag[2, 2], s_frag[2, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
            p20 = ex2_approx_f32(e20)
            p21 = ex2_approx_f32(e21)
            p22 = ex2_approx_f32(e22)
            p23 = ex2_approx_f32(e23)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p20, p21)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p22, p23)

            e30, e31 = fma_rn_f32x2(s_frag[3, 0], s_frag[3, 1], softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
            e32, e33 = fma_rn_f32x2(s_frag[3, 2], s_frag[3, 3], softmax_scale_log2, softmax_scale_log2, m_bias_hi, m_bias_hi)
            p30 = ex2_approx_f32(e30)
            p31 = ex2_approx_f32(e31)
            p32 = ex2_approx_f32(e32)
            p33 = ex2_approx_f32(e33)
            lsum_lo0, lsum_lo1 = add_rn_f32x2(lsum_lo0, lsum_lo1, p30, p31)
            lsum_hi0, lsum_hi1 = add_rn_f32x2(lsum_hi0, lsum_hi1, p32, p33)
            u23_lo = fp8x4_from_floats(p20, p21, p30, p31)
            u23_hi = fp8x4_from_floats(p22, p23, p32, p33)

            # PV: zero-SMEM register-direct P + paired ldmatrix.x4 on s_V overlapped with lsum reduction
            a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo, u01_hi, u23_lo, u23_hi, lane)
            lsum_lo = lsum_lo0 + lsum_lo1
            lsum_hi = lsum_hi0 + lsum_hi1
            v_base_stage = k_st_cur + v_k_delta + cutlass.Uint32(v_base0)
            for np in cutlass.range_constexpr(n_pv_pairs):
                b00, b01, b10, b11 = ldmatrix_x4(v_base_stage + cutlass.Uint32(np * 16 * _BC))
                nt0 = np * 2
                nt1 = nt0 + 1
                pv_acc[nt0, 0], pv_acc[nt0, 1], pv_acc[nt0, 2], pv_acc[nt0, 3] = mma_m16n8k32_fp8_f32(
                    pv_acc[nt0, 0], pv_acc[nt0, 1], pv_acc[nt0, 2], pv_acc[nt0, 3],
                    a0, a1, a2, a3,
                    b00, b01,
                )
                pv_acc[nt1, 0], pv_acc[nt1, 1], pv_acc[nt1, 2], pv_acc[nt1, 3] = mma_m16n8k32_fp8_f32(
                    pv_acc[nt1, 0], pv_acc[nt1, 1], pv_acc[nt1, 2], pv_acc[nt1, 3],
                    a0, a1, a2, a3,
                    b10, b11,
                )
                if cutlass.const_expr(np == 0):
                    lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
                    lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
                if cutlass.const_expr(np == 1):
                    lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
                    lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))
                    l_lo = l_lo + lsum_lo
                    l_hi = l_hi + lsum_hi

            if cutlass.const_expr(stages == 2):
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                k_tmp = k_st_cur
                k_st_cur = k_st_nxt
                k_st_nxt = k_tmp
            else:
                cute.arch.cp_async_wait_group(1)
                cute.arch.barrier()
                k_tmp = k_st_cur
                k_st_cur = k_st_nxt
                k_st_nxt = k_st_pf
                k_st_pf = k_tmp
            kv_tile = kv_tile + cutlass.Int32(1)

        if cutlass.const_expr(stages == 3):
            if n_kv_tiles > cutlass.Int32(0):
                cute.arch.cp_async_wait_group(0)

        # Epilogue: both pv_acc (unscaled FP8 PV) and l_lo/l_hi carry factor 256 -> cancels cleanly (1.0 / l256)!
        inv_l_lo = cutlass.Float32(0.0)
        if l_lo > cutlass.Float32(0.0):
            inv_l_lo = div_rn_f32(cutlass.Float32(1.0), l_lo)
        inv_l_hi = cutlass.Float32(0.0)
        if l_hi > cutlass.Float32(0.0):
            inv_l_hi = div_rn_f32(cutlass.Float32(1.0), l_hi)

        Vsc_base = cutlass.Int64(h_kv) * cutlass.Int64(head_dim)
        o_row_stride_u32 = cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 2)
        O_base_u32 = cutlass.Int64(q_lo + q_row_base_b) * o_row_stride_u32 + cutlass.Int64(h * cutlass.Int32(head_dim // 2))
        o_r0_off = O_base_u32 + cutlass.Int64(row) * o_row_stride_u32
        o_r8_off = O_base_u32 + cutlass.Int64(row + cutlass.Int32(8)) * o_row_stride_u32

        for nt in cutlass.range_constexpr(n_pv_tiles):
            n_col = cutlass.Int32(nt * 8) + (tid_g << cutlass.Int32(1))
            vs0 = V_chan_scale_f32[Vsc_base + cutlass.Int64(n_col)]
            vs1 = V_chan_scale_f32[Vsc_base + cutlass.Int64(n_col + cutlass.Int32(1))]
            n_u32 = cutlass.Int64(nt * 4) + cutlass.Int64(tid_g)
            if q_row_lo_b < q_seq_len:
                s0, s1 = mul_rn_f32x2(inv_l_lo, inv_l_lo, vs0, vs1)
                o0, o1 = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], s0, s1)
                O_u32[o_r0_off + n_u32] = f32x2_to_bf16x2(o0, o1)
            if q_row_hi_b < q_seq_len:
                s2, s3 = mul_rn_f32x2(inv_l_hi, inv_l_hi, vs0, vs1)
                o2, o3 = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], s2, s3)
                O_u32[o_r8_off + n_u32] = f32x2_to_bf16x2(o2, o3)

        wu = wu + gdim
        if wu < total_work:
            cute.arch.barrier()

    if pdl != cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


@cute.jit
def mxfp8_attn_paged_d32_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    qo_indptr: cute.Tensor,
    paged_kv_indices: cute.Tensor,
    paged_kv_indptr: cute.Tensor,
    paged_kv_last_page_len: cute.Tensor,
    work_units: cute.Tensor,
    O_u32: cute.Tensor,
    total_work: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    causal: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_attn_paged_kernel(
        Q_u32, Qs_u8, K_pool_u8, K_chan_scale_u8, V_pool_u8, V_chan_scale_f32,
        qo_indptr, paged_kv_indices, paged_kv_indptr, paged_kv_last_page_len,
        work_units, O_u32,
        total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
        32, 3,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=4,
        preferred_smem_carveout=100,
    )


@cute.jit
def mxfp8_attn_paged_d64_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    qo_indptr: cute.Tensor,
    paged_kv_indices: cute.Tensor,
    paged_kv_indptr: cute.Tensor,
    paged_kv_last_page_len: cute.Tensor,
    work_units: cute.Tensor,
    O_u32: cute.Tensor,
    total_work: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    causal: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_attn_paged_kernel(
        Q_u32, Qs_u8, K_pool_u8, K_chan_scale_u8, V_pool_u8, V_chan_scale_f32,
        qo_indptr, paged_kv_indices, paged_kv_indptr, paged_kv_last_page_len,
        work_units, O_u32,
        total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
        64, 3,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=4,
        preferred_smem_carveout=100,
    )


@cute.jit
def mxfp8_attn_paged_d128_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    qo_indptr: cute.Tensor,
    paged_kv_indices: cute.Tensor,
    paged_kv_indptr: cute.Tensor,
    paged_kv_last_page_len: cute.Tensor,
    work_units: cute.Tensor,
    O_u32: cute.Tensor,
    total_work: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    causal: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_attn_paged_kernel(
        Q_u32, Qs_u8, K_pool_u8, K_chan_scale_u8, V_pool_u8, V_chan_scale_f32,
        qo_indptr, paged_kv_indices, paged_kv_indptr, paged_kv_last_page_len,
        work_units, O_u32,
        total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
        128, 3,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=3,
        preferred_smem_carveout=100,
    )


@cute.jit
def mxfp8_attn_paged_d256_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    qo_indptr: cute.Tensor,
    paged_kv_indices: cute.Tensor,
    paged_kv_indptr: cute.Tensor,
    paged_kv_last_page_len: cute.Tensor,
    work_units: cute.Tensor,
    O_u32: cute.Tensor,
    total_work: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    causal: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_attn_paged_kernel(
        Q_u32, Qs_u8, K_pool_u8, K_chan_scale_u8, V_pool_u8, V_chan_scale_f32,
        qo_indptr, paged_kv_indices, paged_kv_indptr, paged_kv_last_page_len,
        work_units, O_u32,
        total_work, num_q_heads, num_kv_heads, page_size, causal, softmax_scale_log2, pdl,
        256, 2,
    ).launch(
        grid=[grid_x, 1, 1],
        block=[_THREADS, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )
