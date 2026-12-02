"""SM120 (RTX 5090 / sm_120a) CuTe-DSL MXFP8 paged-KV ragged prefill/extend kernels (Phase 5).

AOT-compiled to .o/.cubin with --enable-tvm-ffi and use_tvm_ffi_env_stream=True.
Supports head_dim D in {32, 64, 128, 256}, arbitrary page_size % 32 == 0, native GQA,
ragged Q via qo_indptr + work_units, per-row exact UE8M0 Q scales, global UE8M0 K channel
scales (hardware block-scaled QK MMA), plain FP8 PV MMA with per-channel FP32 V scale
epilogue, and causal extend masking with kv_offset_history = kv_seq_len - q_seq_len.

Never add `from __future__ import annotations` in this module.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.mma_sm120 import (
    ex2_approx_f32,
    f32x2_to_bf16x2,
    mma_m16n8k32_fp8_f32,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import (
    div_rn_f32,
    fmax_f32,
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
_P_SCALE_F32 = 256.0
_INV_P_SCALE_F32 = 1.0 / 256.0


@dsl_user_op
def _cp_async_cg_16(smem_ptr: cute.Pointer, gmem_ptr: cute.Pointer, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            gmem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _zero_shared_16(smem_ptr: cute.Pointer, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "st.shared.v4.u32 [$0], {0, 0, 0, 0};",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldmatrix_x2(smem_ptr: cute.Pointer, *, loc=None, ip=None):
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip))
    r1 = cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip))
    return r0, r1


@dsl_user_op
def _ldmatrix_x4(smem_ptr: cute.Pointer, *, loc=None, ip=None):
    res = llvm.inline_asm(
        cutlass._mlir.ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = cutlass.Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip))
    r1 = cutlass.Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip))
    r2 = cutlass.Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip))
    r3 = cutlass.Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip))
    return r0, r1, r2, r3


@dsl_user_op
def _cvt_e4m3x2_f32(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint16:
    res = llvm.inline_asm(
        T.i16(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
        "=h,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint16(res)


@dsl_user_op
def _st_shared_u16(smem_ptr: cute.Pointer, val: cutlass.Uint16, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            cutlass.Uint16(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.u16 [$0], $1;",
        "r,h",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _swizzle_off(r: cutlass.Int32, c: cutlass.Int32, cols: cutlass.Constexpr[int]) -> cutlass.Int32:
    if cutlass.const_expr(cols == 32):
        return ((r << cutlass.Int32(5)) + c) ^ (((r >> cutlass.Int32(2)) & cutlass.Int32(1)) << cutlass.Int32(4))
    if cutlass.const_expr(cols == 64):
        return ((r << cutlass.Int32(6)) + c) ^ (((r >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4))
    if cutlass.const_expr(cols == 128):
        return ((r << cutlass.Int32(7)) + c) ^ ((r & cutlass.Int32(7)) << cutlass.Int32(4))
    return ((r << cutlass.Int32(8)) + c) ^ ((r & cutlass.Int32(7)) << cutlass.Int32(4))


@cute.jit
def _issue_paged_kv_stage(
    s_K: cute.Tensor,
    s_V: cute.Tensor,
    K_pool_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    paged_kv_indices: cute.Tensor,
    kv_page_lo: cutlass.Int32,
    h_kv: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    page_size: cutlass.Int32,
    tidx: cutlass.Int32,
    stage: cutlass.Int32,
    kv_tile: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
):
    stage_k_bytes = _BC * head_dim
    stage_v_bytes = head_dim * _BC

    kv_token_start = kv_tile << cutlass.Int32(5)
    page_outer = kv_token_start // page_size
    page_inner = kv_token_start - page_outer * page_size
    page_idx = paged_kv_indices[kv_page_lo + page_outer]

    kv_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(head_dim)
    K_page_off = (
        (cutlass.Int64(page_idx) * cutlass.Int64(page_size) + cutlass.Int64(page_inner)) * kv_stride
        + cutlass.Int64(h_kv * cutlass.Int32(head_dim))
    )

    v_d_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(page_size)
    V_page_off = (
        cutlass.Int64(page_idx) * cutlass.Int64(head_dim) * v_d_stride
        + cutlass.Int64(h_kv) * cutlass.Int64(page_size)
        + cutlass.Int64(page_inner)
    )

    k_ops = (_BC * head_dim) // 16
    k_chunks_per_row = head_dim // 16
    k_stage_off = stage * cutlass.Int32(stage_k_bytes)
    k_idx = tidx
    while k_idx < cutlass.Int32(k_ops):
        k_s_idx = k_idx // cutlass.Int32(k_chunks_per_row)
        k_d_offs = (k_idx - k_s_idx * cutlass.Int32(k_chunks_per_row)) << cutlass.Int32(4)
        k_src_off = K_page_off + cutlass.Int64(k_s_idx) * kv_stride + cutlass.Int64(k_d_offs)
        k_dst_off = k_stage_off + _swizzle_off(k_s_idx, k_d_offs, head_dim)
        _cp_async_cg_16(s_K.iterator + k_dst_off, K_pool_u8.iterator + k_src_off)
        k_idx = k_idx + cutlass.Int32(_THREADS)

    v_ops = (head_dim * _BC) // 16
    v_chunks_per_row = _BC // 16
    v_stage_off = stage * cutlass.Int32(stage_v_bytes)
    v_idx = tidx
    while v_idx < cutlass.Int32(v_ops):
        v_d_idx = v_idx // cutlass.Int32(v_chunks_per_row)
        v_s_offs = (v_idx - v_d_idx * cutlass.Int32(v_chunks_per_row)) << cutlass.Int32(4)
        v_src_off = V_page_off + cutlass.Int64(v_d_idx) * v_d_stride + cutlass.Int64(v_s_offs)
        v_dst_off = v_stage_off + _swizzle_off(v_d_idx, v_s_offs, _BC)
        _cp_async_cg_16(s_V.iterator + v_dst_off, V_pool_u8.iterator + v_src_off)
        v_idx = v_idx + cutlass.Int32(_THREADS)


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
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    if pdl != cutlass.Int32(0):
        pdl_wait_fence()

    n_kblk = head_dim // 32
    n_qk_tiles = _BC // 8
    n_pv_tiles = head_dim // 8
    n_scale_words = (n_kblk + 3) // 4
    stage_k_bytes = _BC * head_dim
    stage_v_bytes = head_dim * _BC
    p_bytes = _BR * _BC
    use_smem_q = head_dim == 256
    q_bytes = _BR * head_dim if use_smem_q else 16

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    row = lane >> cutlass.Int32(2)
    tid_g = lane & cutlass.Int32(3)

    smem = cutlass.utils.SmemAllocator()
    s_K = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2 * stage_k_bytes,)), byte_alignment=1024)
    s_V = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2 * stage_v_bytes,)), byte_alignment=1024)
    s_P = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((p_bytes,)), byte_alignment=1024)
    s_Q = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((q_bytes,)), byte_alignment=1024)

    gqa_group = num_q_heads // num_kv_heads
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))

    qfrag_k = 1 if use_smem_q else n_kblk
    qfrag = cute.make_rmem_tensor((qfrag_k, 4), cutlass.Uint32)
    qs_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    ks_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
    s_frag = cute.make_rmem_tensor((n_qk_tiles, 4), cutlass.Float32)
    pv_acc = cute.make_rmem_tensor((n_pv_tiles, 4), cutlass.Float32)

    wu = bidx
    while wu < total_work:
        wu3 = wu * cutlass.Int32(3)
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
            Q_cta_byte = cutlass.Int64(q_lo + q_cta_base_b) * q_byte_stride + cutlass.Int64(h * cutlass.Int32(head_dim))
            q_ops = (_BR * head_dim) // 16
            q_chunks = head_dim // 16
            qi = tidx
            while qi < cutlass.Int32(q_ops):
                qr = qi // cutlass.Int32(q_chunks)
                qc = (qi - qr * cutlass.Int32(q_chunks)) << cutlass.Int32(4)
                q_dst = s_Q.iterator + _swizzle_off(qr, qc, head_dim)
                if q_cta_base_b + qr < q_seq_len:
                    _cp_async_cg_16(
                        q_dst,
                        Q_u32.iterator + ((Q_cta_byte + cutlass.Int64(qr) * q_byte_stride + cutlass.Int64(qc)) >> cutlass.Int64(2)),
                    )
                else:
                    _zero_shared_16(q_dst)
                qi = qi + cutlass.Int32(_THREADS)
            cute.arch.cp_async_commit_group()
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
            Qs_base = (cutlass.Int64(qs_tile) * cutlass.Int64(num_q_heads) + cutlass.Int64(h)) * cutlass.Int64(n_kblk)
            for sw in cutlass.range_constexpr(n_scale_words):
                packed_q = cutlass.Uint32(0)
                for bi in cutlass.range_constexpr(4):
                    kb = sw * 4 + bi
                    if cutlass.const_expr(kb < n_kblk):
                        packed_q = packed_q | (cutlass.Uint32(Qs_u8[Qs_base + cutlass.Int64(kb)]) << cutlass.Uint32(bi * 8))
                qs_w[sw] = packed_q
        else:
            for sw in cutlass.range_constexpr(n_scale_words):
                qs_w[sw] = cutlass.Uint32(0x7F7F7F7F)

        # Global K channel scales (UE8M0)
        Ksc_base = cutlass.Int64(h_kv) * cutlass.Int64(n_kblk)
        for sw in cutlass.range_constexpr(n_scale_words):
            packed_k = cutlass.Uint32(0)
            for bi in cutlass.range_constexpr(4):
                kb = sw * 4 + bi
                if cutlass.const_expr(kb < n_kblk):
                    packed_k = packed_k | (cutlass.Uint32(K_chan_scale_u8[Ksc_base + cutlass.Int64(kb)]) << cutlass.Uint32(bi * 8))
            ks_w[sw] = packed_k

        # Unified per-row inclusive max KV column limit
        k_max_lo = kv_seq_len - cutlass.Int32(1)
        k_max_hi = kv_seq_len - cutlass.Int32(1)
        if causal != cutlass.Int32(0):
            q_abs_lo = kv_offset_history + q_row_lo_b
            q_abs_hi = kv_offset_history + q_row_hi_b
            if q_abs_lo < k_max_lo:
                k_max_lo = q_abs_lo
            if q_abs_hi < k_max_hi:
                k_max_hi = q_abs_hi
        if q_row_lo_b >= q_seq_len:
            k_max_lo = cutlass.Int32(-1)
        if q_row_hi_b >= q_seq_len:
            k_max_hi = cutlass.Int32(-1)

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

        if cutlass.const_expr(use_smem_q):
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()

        curr = cutlass.Int32(0)
        nxt = cutlass.Int32(1)
        if n_kv_tiles > cutlass.Int32(0):
            _issue_paged_kv_stage(
                s_K, s_V, K_pool_u8, V_pool_u8, paged_kv_indices,
                kv_page_lo, h_kv, num_kv_heads, page_size,
                tidx, cutlass.Int32(0), cutlass.Int32(0),
                head_dim,
            )
            cute.arch.cp_async_commit_group()

        kv_tile = cutlass.Int32(0)
        while kv_tile < n_kv_tiles:
            if kv_tile + cutlass.Int32(1) < n_kv_tiles:
                _issue_paged_kv_stage(
                    s_K, s_V, K_pool_u8, V_pool_u8, paged_kv_indices,
                    kv_page_lo, h_kv, num_kv_heads, page_size,
                    tidx, nxt, kv_tile + cutlass.Int32(1),
                    head_dim,
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()

            # QK with factored constant-stride swizzled smem base
            k_stage_off = curr * cutlass.Int32(stage_k_bytes)
            k_base0 = _swizzle_off(lane & cutlass.Int32(7), (lane & cutlass.Int32(8)) << cutlass.Int32(1), head_dim)
            kc_base = (kv_tile << cutlass.Int32(5)) + (tid_g << cutlass.Int32(1))

            if cutlass.const_expr(use_smem_q):
                for nt in cutlass.range_constexpr(n_qk_tiles):
                    s_frag[nt, 0] = cutlass.Float32(0.0)
                    s_frag[nt, 1] = cutlass.Float32(0.0)
                    s_frag[nt, 2] = cutlass.Float32(0.0)
                    s_frag[nt, 3] = cutlass.Float32(0.0)
                q_ldm_row = (warp << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
                q_base0 = _swizzle_off(q_ldm_row, lane & cutlass.Int32(16), head_dim)
                for kb in cutlass.range_constexpr(n_kblk):
                    q_off_kb = (q_base0 ^ cutlass.Int32((kb & 3) << 5)) + cutlass.Int32((kb >> 2) * 128)
                    qa0, qa1, qa2, qa3 = _ldmatrix_x4(s_Q.iterator + q_off_kb)
                    k_off_kb = k_stage_off + (k_base0 ^ cutlass.Int32((kb & 3) << 5)) + cutlass.Int32((kb >> 2) * 128)
                    for nt in cutlass.range_constexpr(n_qk_tiles):
                        b0, b1 = _ldmatrix_x2(s_K.iterator + (k_off_kb + cutlass.Int32(nt * 8 * head_dim)))
                        s_frag[nt, 0], s_frag[nt, 1], s_frag[nt, 2], s_frag[nt, 3] = mma_m16n8k32_mxf8_f32(
                            s_frag[nt, 0], s_frag[nt, 1], s_frag[nt, 2], s_frag[nt, 3],
                            qa0, qa1, qa2, qa3,
                            b0, b1,
                            qs_w[kb // 4], ks_w[kb // 4],
                            kb & 3, kb & 3,
                        )
                for nt in cutlass.range_constexpr(n_qk_tiles):
                    s0 = s_frag[nt, 0] * softmax_scale_log2
                    s1 = s_frag[nt, 1] * softmax_scale_log2
                    s2 = s_frag[nt, 2] * softmax_scale_log2
                    s3 = s_frag[nt, 3] * softmax_scale_log2
                    kc0 = kc_base + cutlass.Int32(nt * 8)
                    kc1 = kc0 + cutlass.Int32(1)
                    if kc0 > k_max_lo:
                        s0 = neg_inf
                    if kc1 > k_max_lo:
                        s1 = neg_inf
                    if kc0 > k_max_hi:
                        s2 = neg_inf
                    if kc1 > k_max_hi:
                        s3 = neg_inf
                    s_frag[nt, 0] = s0
                    s_frag[nt, 1] = s1
                    s_frag[nt, 2] = s2
                    s_frag[nt, 3] = s3
            else:
                for nt in cutlass.range_constexpr(n_qk_tiles):
                    d0 = cutlass.Float32(0.0)
                    d1 = cutlass.Float32(0.0)
                    d2 = cutlass.Float32(0.0)
                    d3 = cutlass.Float32(0.0)
                    k_nt_off = k_stage_off + cutlass.Int32(nt * 8 * head_dim)
                    for kb in cutlass.range_constexpr(n_kblk):
                        k_off_kb = k_nt_off + (k_base0 ^ cutlass.Int32((kb & 3) << 5))
                        b0, b1 = _ldmatrix_x2(s_K.iterator + k_off_kb)
                        d0, d1, d2, d3 = mma_m16n8k32_mxf8_f32(
                            d0, d1, d2, d3,
                            qfrag[kb, 0], qfrag[kb, 1], qfrag[kb, 2], qfrag[kb, 3],
                            b0, b1,
                            qs_w[kb // 4], ks_w[kb // 4],
                            kb & 3, kb & 3,
                        )
                    s0 = d0 * softmax_scale_log2
                    s1 = d1 * softmax_scale_log2
                    s2 = d2 * softmax_scale_log2
                    s3 = d3 * softmax_scale_log2
                    kc0 = kc_base + cutlass.Int32(nt * 8)
                    kc1 = kc0 + cutlass.Int32(1)
                    if kc0 > k_max_lo:
                        s0 = neg_inf
                    if kc1 > k_max_lo:
                        s1 = neg_inf
                    if kc0 > k_max_hi:
                        s2 = neg_inf
                    if kc1 > k_max_hi:
                        s3 = neg_inf
                    s_frag[nt, 0] = s0
                    s_frag[nt, 1] = s1
                    s_frag[nt, 2] = s2
                    s_frag[nt, 3] = s3

            # Online softmax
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
            if m_lo != neg_inf:
                alpha_lo = ex2_approx_f32(m_lo - new_max_lo)
            alpha_hi = cutlass.Float32(1.0)
            if m_hi != neg_inf:
                alpha_hi = ex2_approx_f32(m_hi - new_max_hi)

            m_sub_lo = new_max_lo
            if new_max_lo == neg_inf:
                m_sub_lo = cutlass.Float32(0.0)
            m_sub_hi = new_max_hi
            if new_max_hi == neg_inf:
                m_sub_hi = cutlass.Float32(0.0)

            lsum_lo = cutlass.Float32(0.0)
            lsum_hi = cutlass.Float32(0.0)
            for nt in cutlass.range_constexpr(n_qk_tiles):
                p0 = ex2_approx_f32(s_frag[nt, 0] - m_sub_lo)
                p1 = ex2_approx_f32(s_frag[nt, 1] - m_sub_lo)
                p2 = ex2_approx_f32(s_frag[nt, 2] - m_sub_hi)
                p3 = ex2_approx_f32(s_frag[nt, 3] - m_sub_hi)
                s_frag[nt, 0] = p0
                s_frag[nt, 1] = p1
                s_frag[nt, 2] = p2
                s_frag[nt, 3] = p3
                lsum_lo = lsum_lo + p0 + p1
                lsum_hi = lsum_hi + p2 + p3
            lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(2))
            lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(2))
            lsum_lo = lsum_lo + shfl_bfly_f32(lsum_lo, cutlass.Int32(1))
            lsum_hi = lsum_hi + shfl_bfly_f32(lsum_hi, cutlass.Int32(1))

            l_lo = l_lo * alpha_lo + lsum_lo
            l_hi = l_hi * alpha_hi + lsum_hi
            m_lo = new_max_lo
            m_hi = new_max_hi

            for nt in cutlass.range_constexpr(n_pv_tiles):
                pv_acc[nt, 0] = pv_acc[nt, 0] * alpha_lo
                pv_acc[nt, 1] = pv_acc[nt, 1] * alpha_lo
                pv_acc[nt, 2] = pv_acc[nt, 2] * alpha_hi
                pv_acc[nt, 3] = pv_acc[nt, 3] * alpha_hi

            # Quantize P * 256 -> FP8 e4m3x2 into swizzled s_P using single base register
            p_row_lo = (warp << cutlass.Int32(4)) + row
            p_base_lo = _swizzle_off(p_row_lo, tid_g << cutlass.Int32(1), _BC)
            p_scale_f = cutlass.Float32(_P_SCALE_F32)
            for nt in cutlass.range_constexpr(n_qk_tiles):
                p_off_lo = (p_base_lo ^ cutlass.Int32((nt >> 1) << 4)) + cutlass.Int32((nt & 1) * 8)
                pack_lo = _cvt_e4m3x2_f32(s_frag[nt, 0] * p_scale_f, s_frag[nt, 1] * p_scale_f)
                pack_hi = _cvt_e4m3x2_f32(s_frag[nt, 2] * p_scale_f, s_frag[nt, 3] * p_scale_f)
                _st_shared_u16(s_P.iterator + p_off_lo, pack_lo)
                _st_shared_u16(s_P.iterator + (p_off_lo + cutlass.Int32(8 * _BC)), pack_hi)
            cute.arch.sync_warp()

            # PV: single swizzled base + constant-immediate nt stride
            v_stage_off = curr * cutlass.Int32(stage_v_bytes)
            p_ldm_row = (warp << cutlass.Int32(4)) + (lane & cutlass.Int32(15))
            a0, a1, a2, a3 = _ldmatrix_x4(s_P.iterator + _swizzle_off(p_ldm_row, lane & cutlass.Int32(16), _BC))

            v_base_stage = v_stage_off + _swizzle_off(lane & cutlass.Int32(7), (lane & cutlass.Int32(8)) << cutlass.Int32(1), _BC)
            for nt in cutlass.range_constexpr(n_pv_tiles):
                b0, b1 = _ldmatrix_x2(s_V.iterator + (v_base_stage + cutlass.Int32(nt * 8 * _BC)))
                pv_acc[nt, 0], pv_acc[nt, 1], pv_acc[nt, 2], pv_acc[nt, 3] = mma_m16n8k32_fp8_f32(
                    pv_acc[nt, 0], pv_acc[nt, 1], pv_acc[nt, 2], pv_acc[nt, 3],
                    a0, a1, a2, a3,
                    b0, b1,
                )

            curr = curr ^ cutlass.Int32(1)
            nxt = nxt ^ cutlass.Int32(1)
            cute.arch.barrier()
            kv_tile = kv_tile + cutlass.Int32(1)

        # Epilogue
        inv_l_lo = cutlass.Float32(0.0)
        if l_lo > cutlass.Float32(0.0):
            inv_l_lo = div_rn_f32(cutlass.Float32(_INV_P_SCALE_F32), l_lo)
        inv_l_hi = cutlass.Float32(0.0)
        if l_hi > cutlass.Float32(0.0):
            inv_l_hi = div_rn_f32(cutlass.Float32(_INV_P_SCALE_F32), l_hi)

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
                O_u32[o_r0_off + n_u32] = f32x2_to_bf16x2(
                    pv_acc[nt, 0] * (inv_l_lo * vs0),
                    pv_acc[nt, 1] * (inv_l_lo * vs1),
                )
            if q_row_hi_b < q_seq_len:
                O_u32[o_r8_off + n_u32] = f32x2_to_bf16x2(
                    pv_acc[nt, 2] * (inv_l_hi * vs0),
                    pv_acc[nt, 3] * (inv_l_hi * vs1),
                )

        cute.arch.barrier()
        wu = wu + gdim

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
        32,
    ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=True)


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
        64,
    ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=True)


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
        128,
    ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=True)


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
        256,
    ).launch(grid=[grid_x, 1, 1], block=[_THREADS, 1, 1], stream=stream, use_pdl=True)
