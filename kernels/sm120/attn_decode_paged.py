"""SM120 (RTX 5090 / sm_120a) CuTe-DSL MXFP8 paged-KV single-token decode kernels (Phase 5).

AOT-compiled to .o/.cubin with --enable-tvm-ffi and use_tvm_ffi_env_stream=True.
Cross-batch warp-packed architecture (independent warps, zero CTA barriers):
  - D=32  : 4 warps/CTA, Bc=32, stages=2 (18 KB smem)
  - D=64  : 4 warps/CTA, Bc=32, stages=2 (34 KB smem)
  - D=128 : 2 warps/CTA, Bc=32, stages=2 (33 KB smem)
  - D=256 : 2 warps/CTA, Bc=32, stages=1 + swizzled s_Q (41 KB smem)

Supports arbitrary page_size % 32 == 0, GQA groups up to 64 (zero overhead for <= 16),
seq_lens == 0 (zero NaN), and split-KV with fused last-CTA GPU-scoped atomic reduction
matching DecodePagedPlan (monotonic eager counters + CUDA Graph capture/replay).

Never add `from __future__ import annotations` in this module.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.mma_sm120 import (
    ex2_approx_f32,
    f32_to_bf16_u16,
    f32x2_to_bf16x2,
    mma_m16n8k32_fp8_f32,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import (
    div_rn_f32,
    fmax_f32,
    shfl_bfly_f32,
    shfl_idx_u32,
    u32_as_float,
)
from kernels.common.sync import (
    pdl_launch_dependents_fence,
    pdl_wait_fence,
)

_BC = 32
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
        "r,l,~{memory}",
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
        "r,~{memory}",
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
        "r,h,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_u32(gmem_ptr: cute.Pointer, val: cutlass.Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            gmem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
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
def _issue_decode_kv_stage(
    s_K: cute.Tensor,
    s_V: cute.Tensor,
    K_pool_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    block_table: cute.Tensor,
    b: cutlass.Int32,
    h_kv: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    page_size: cutlass.Int32,
    page_bc_ratio: cutlass.Int32,
    warp_k_base: cutlass.Int32,
    warp_v_base: cutlass.Int32,
    lane: cutlass.Int32,
    stage: cutlass.Int32,
    kv_tile: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
):
    stage_k_bytes = _BC * head_dim
    stage_v_bytes = head_dim * _BC

    page_outer = kv_tile // page_bc_ratio
    page_inner = kv_tile - page_outer * page_bc_ratio
    slot = block_table[cutlass.Int64(b) * cutlass.Int64(max_blocks) + cutlass.Int64(page_outer)]

    kv_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(head_dim)
    K_page_off = (
        (cutlass.Int64(slot) * cutlass.Int64(page_size) + cutlass.Int64(page_inner << cutlass.Int32(5))) * kv_row_stride
        + cutlass.Int64(h_kv * cutlass.Int32(head_dim))
    )

    v_d_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(page_size)
    V_page_off = (
        cutlass.Int64(slot) * cutlass.Int64(head_dim) * v_d_stride
        + cutlass.Int64(h_kv) * cutlass.Int64(page_size)
        + cutlass.Int64(page_inner << cutlass.Int32(5))
    )

    # Compact runtime loops prevent LLVM LSR from hoisting 64-bit pointers across the KV loop.
    k_ops = (_BC * head_dim) // 16
    k_chunks_per_row = head_dim // 16
    k_stage_off = warp_k_base + stage * cutlass.Int32(stage_k_bytes)
    k_idx = lane
    while k_idx < cutlass.Int32(k_ops):
        k_s_idx = k_idx // cutlass.Int32(k_chunks_per_row)
        k_d_offs = (k_idx - k_s_idx * cutlass.Int32(k_chunks_per_row)) << cutlass.Int32(4)
        k_src_off = K_page_off + cutlass.Int64(k_s_idx) * kv_row_stride + cutlass.Int64(k_d_offs)
        k_dst_off = k_stage_off + _swizzle_off(k_s_idx, k_d_offs, head_dim)
        _cp_async_cg_16(s_K.iterator + k_dst_off, K_pool_u8.iterator + k_src_off)
        k_idx = k_idx + cutlass.Int32(32)

    v_ops = (head_dim * _BC) // 16
    v_chunks_per_row = _BC // 16
    v_stage_off = warp_v_base + stage * cutlass.Int32(stage_v_bytes)
    v_idx = lane
    while v_idx < cutlass.Int32(v_ops):
        v_d_idx = v_idx // cutlass.Int32(v_chunks_per_row)
        v_s_offs = (v_idx - v_d_idx * cutlass.Int32(v_chunks_per_row)) << cutlass.Int32(4)
        v_src_off = V_page_off + cutlass.Int64(v_d_idx) * v_d_stride + cutlass.Int64(v_s_offs)
        v_dst_off = v_stage_off + _swizzle_off(v_d_idx, v_s_offs, _BC)
        _cp_async_cg_16(s_V.iterator + v_dst_off, V_pool_u8.iterator + v_src_off)
        v_idx = v_idx + cutlass.Int32(32)


@cute.kernel
def _mxfp8_decode_paged_kernel(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    block_table: cute.Tensor,
    seq_lens: cute.Tensor,
    O_u16: cute.Tensor,
    M_partial: cute.Tensor,
    L_partial: cute.Tensor,
    O_partial: cute.Tensor,
    sync_counter: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    num_splits: cutlass.Int32,
    target_counter: cutlass.Int32,
    has_sync: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    pdl: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    stages: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    pdl_wait_fence()

    n_kblk = head_dim // 32
    n_qk_tiles = _BC // 8
    n_pv_tiles = head_dim // 8
    n_scale_words = (n_kblk + 3) // 4
    k_per_lane = head_dim // 32

    stage_k_bytes = _BC * head_dim
    stage_v_bytes = head_dim * _BC
    warp_k_bytes = stages * stage_k_bytes
    warp_v_bytes = stages * stage_v_bytes
    warp_p_bytes = 16 * _BC
    use_smem_q = head_dim == 256
    warp_q_bytes = 16 * head_dim if use_smem_q else 16

    smem = cutlass.utils.SmemAllocator()
    s_K = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((num_warps * warp_k_bytes,)), byte_alignment=1024)
    s_V = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((num_warps * warp_v_bytes,)), byte_alignment=1024)
    s_P = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((num_warps * warp_p_bytes,)), byte_alignment=1024)
    s_Q = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((num_warps * warp_q_bytes,)), byte_alignment=1024)

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    row = lane >> cutlass.Int32(2)
    tid_g = lane & cutlass.Int32(3)

    gqa_group = num_q_heads // num_kv_heads
    q_groups_per_kv = (gqa_group + cutlass.Int32(15)) >> cutlass.Int32(4)
    total_wu = batch * num_kv_heads * q_groups_per_kv
    wu_id = bidx * cutlass.Int32(num_warps) + warp
    split_id = bidy

    if wu_id < total_wu and split_id < num_splits:
        bh = wu_id // q_groups_per_kv
        q_grp = wu_id - bh * q_groups_per_kv
        b = bh // num_kv_heads
        h_kv = bh - b * num_kv_heads
        g_base = q_grp << cutlass.Int32(4)

        seq_len = seq_lens[b]
        page_bc_ratio = page_size >> cutlass.Int32(5)
        neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))

        # Compute split KV-tile bounds (never early-return on empty split so atomic counter always fires)
        n_kv_tiles_total = cutlass.Int32(0)
        if seq_len > cutlass.Int32(0):
            n_kv_tiles_total = (seq_len + cutlass.Int32(_BC - 1)) >> cutlass.Int32(5)
        kv_tile_start = cutlass.Int32(0)
        kv_tile_end = cutlass.Int32(0)
        n_kv_tiles = cutlass.Int32(0)
        if n_kv_tiles_total > cutlass.Int32(0):
            tiles_per_split = (n_kv_tiles_total + num_splits - cutlass.Int32(1)) // num_splits
            kv_tile_start = split_id * tiles_per_split
            kv_tile_end = kv_tile_start + tiles_per_split
            if kv_tile_end > n_kv_tiles_total:
                kv_tile_end = n_kv_tiles_total
            if kv_tile_start > n_kv_tiles_total:
                kv_tile_start = n_kv_tiles_total
            n_kv_tiles = kv_tile_end - kv_tile_start

        warp_k_base = warp * cutlass.Int32(warp_k_bytes)
        warp_v_base = warp * cutlass.Int32(warp_v_bytes)
        warp_p_base = warp * cutlass.Int32(warp_p_bytes)
        warp_q_base = warp * cutlass.Int32(warp_q_bytes)

        m_row_lo = g_base + row
        m_row_hi = m_row_lo + cutlass.Int32(8)
        h_q_lo = h_kv * gqa_group + m_row_lo
        h_q_hi = h_kv * gqa_group + m_row_hi

        qfrag_k = 1 if use_smem_q else n_kblk
        qfrag = cute.make_rmem_tensor((qfrag_k, 4), cutlass.Uint32)
        if cutlass.const_expr(use_smem_q):
            Q_batch_byte = cutlass.Int64(b) * cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim)
            q_ops = (16 * head_dim) // 16
            q_chunks = head_dim // 16
            qi = lane
            while qi < cutlass.Int32(q_ops):
                qr = qi // cutlass.Int32(q_chunks)
                qc = (qi - qr * cutlass.Int32(q_chunks)) << cutlass.Int32(4)
                q_dst = s_Q.iterator + warp_q_base + _swizzle_off(qr, qc, head_dim)
                if g_base + qr < gqa_group:
                    hq = h_kv * gqa_group + g_base + qr
                    q_src_u32 = (Q_batch_byte + cutlass.Int64(hq) * cutlass.Int64(head_dim) + cutlass.Int64(qc)) >> cutlass.Int64(2)
                    _cp_async_cg_16(q_dst, Q_u32.iterator + q_src_u32)
                else:
                    _zero_shared_16(q_dst)
                qi = qi + cutlass.Int32(32)
            cute.arch.cp_async_commit_group()
        else:
            Q_batch_u32 = cutlass.Int64(b) * cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 4)
            q_lo_off = Q_batch_u32 + cutlass.Int64(h_q_lo) * cutlass.Int64(head_dim // 4)
            q_hi_off = Q_batch_u32 + cutlass.Int64(h_q_hi) * cutlass.Int64(head_dim // 4)
            for kb in cutlass.range_constexpr(n_kblk):
                k4_lo = cutlass.Int64(kb * 8) + cutlass.Int64(tid_g)
                k4_hi = k4_lo + cutlass.Int64(4)
                q0 = cutlass.Uint32(0)
                q2 = cutlass.Uint32(0)
                if m_row_lo < gqa_group:
                    q0 = Q_u32[q_lo_off + k4_lo]
                    q2 = Q_u32[q_lo_off + k4_hi]
                q1 = cutlass.Uint32(0)
                q3 = cutlass.Uint32(0)
                if m_row_hi < gqa_group:
                    q1 = Q_u32[q_hi_off + k4_lo]
                    q3 = Q_u32[q_hi_off + k4_hi]
                qfrag[kb, 0] = q0
                qfrag[kb, 1] = q1
                qfrag[kb, 2] = q2
                qfrag[kb, 3] = q3

        # Group-shared Q scales [B, H_kv, D/32] and global K channel scales [H_kv, D/32]
        qs_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
        ks_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
        Qs_base = (cutlass.Int64(b) * cutlass.Int64(num_kv_heads) + cutlass.Int64(h_kv)) * cutlass.Int64(n_kblk)
        Ksc_base = cutlass.Int64(h_kv) * cutlass.Int64(n_kblk)
        for sw in cutlass.range_constexpr(n_scale_words):
            packed_q = cutlass.Uint32(0)
            packed_k = cutlass.Uint32(0)
            for bi in cutlass.range_constexpr(4):
                kb = sw * 4 + bi
                if cutlass.const_expr(kb < n_kblk):
                    packed_q = packed_q | (cutlass.Uint32(Qs_u8[Qs_base + cutlass.Int64(kb)]) << cutlass.Uint32(bi * 8))
                    packed_k = packed_k | (cutlass.Uint32(K_chan_scale_u8[Ksc_base + cutlass.Int64(kb)]) << cutlass.Uint32(bi * 8))
            qs_w[sw] = packed_q
            ks_w[sw] = packed_k

        s_frag = cute.make_rmem_tensor((n_qk_tiles, 4), cutlass.Float32)
        pv_acc = cute.make_rmem_tensor((n_pv_tiles, 4), cutlass.Float32)
        m_lo = neg_inf
        m_hi = neg_inf
        l_lo = cutlass.Float32(0.0)
        l_hi = cutlass.Float32(0.0)
        for nt in cutlass.range_constexpr(n_pv_tiles):
            pv_acc[nt, 0] = cutlass.Float32(0.0)
            pv_acc[nt, 1] = cutlass.Float32(0.0)
            pv_acc[nt, 2] = cutlass.Float32(0.0)
            pv_acc[nt, 3] = cutlass.Float32(0.0)

        if cutlass.const_expr(use_smem_q):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()

        curr = cutlass.Int32(0)
        nxt = cutlass.Int32(1)
        if cutlass.const_expr(stages == 1):
            nxt = cutlass.Int32(0)
        if n_kv_tiles > cutlass.Int32(0):
            _issue_decode_kv_stage(
                s_K, s_V, K_pool_u8, V_pool_u8, block_table,
                b, h_kv, num_kv_heads, max_blocks, page_size, page_bc_ratio,
                warp_k_base, warp_v_base, lane, cutlass.Int32(0), kv_tile_start,
                head_dim,
            )
            cute.arch.cp_async_commit_group()

        it = cutlass.Int32(0)
        while it < n_kv_tiles:
            kv_tile = kv_tile_start + it
            if cutlass.const_expr(stages == 1):
                cute.arch.cp_async_wait_group(0)
            else:
                if it + cutlass.Int32(1) < n_kv_tiles:
                    _issue_decode_kv_stage(
                        s_K, s_V, K_pool_u8, V_pool_u8, block_table,
                        b, h_kv, num_kv_heads, max_blocks, page_size, page_bc_ratio,
                        warp_k_base, warp_v_base, lane, nxt, kv_tile + cutlass.Int32(1),
                        head_dim,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()

            # QK with factored constant-stride swizzled smem base
            k_stage_off = warp_k_base + curr * cutlass.Int32(stage_k_bytes)
            k_base0 = _swizzle_off(lane & cutlass.Int32(7), (lane & cutlass.Int32(8)) << cutlass.Int32(1), head_dim)

            if cutlass.const_expr(use_smem_q):
                for nt in cutlass.range_constexpr(n_qk_tiles):
                    s_frag[nt, 0] = cutlass.Float32(0.0)
                    s_frag[nt, 1] = cutlass.Float32(0.0)
                    s_frag[nt, 2] = cutlass.Float32(0.0)
                    s_frag[nt, 3] = cutlass.Float32(0.0)
                q_base0 = _swizzle_off(lane & cutlass.Int32(15), lane & cutlass.Int32(16), head_dim)
                for kb in cutlass.range_constexpr(n_kblk):
                    q_off_kb = warp_q_base + (q_base0 ^ cutlass.Int32((kb & 3) << 5)) + cutlass.Int32((kb >> 2) * 128)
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
                    s_frag[nt, 0] = s_frag[nt, 0] * softmax_scale_log2
                    s_frag[nt, 1] = s_frag[nt, 1] * softmax_scale_log2
                    s_frag[nt, 2] = s_frag[nt, 2] * softmax_scale_log2
                    s_frag[nt, 3] = s_frag[nt, 3] * softmax_scale_log2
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
                    s_frag[nt, 0] = d0 * softmax_scale_log2
                    s_frag[nt, 1] = d1 * softmax_scale_log2
                    s_frag[nt, 2] = d2 * softmax_scale_log2
                    s_frag[nt, 3] = d3 * softmax_scale_log2

            # Last KV tile tail masking
            if kv_tile == n_kv_tiles_total - cutlass.Int32(1):
                kc_base = (kv_tile << cutlass.Int32(5)) + (tid_g << cutlass.Int32(1))
                for nt in cutlass.range_constexpr(n_qk_tiles):
                    kc0 = kc_base + cutlass.Int32(nt * 8)
                    kc1 = kc0 + cutlass.Int32(1)
                    if kc0 >= seq_len:
                        s_frag[nt, 0] = neg_inf
                        s_frag[nt, 2] = neg_inf
                    if kc1 >= seq_len:
                        s_frag[nt, 1] = neg_inf
                        s_frag[nt, 3] = neg_inf

            # Online softmax (warp-scoped)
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

            # P * 256 -> FP8 e4m3x2 into warp-local swizzled s_P using single base register
            p_base_lo = _swizzle_off(row, tid_g << cutlass.Int32(1), _BC)
            p_scale_f = cutlass.Float32(_P_SCALE_F32)
            for nt in cutlass.range_constexpr(n_qk_tiles):
                p_off_lo = warp_p_base + (p_base_lo ^ cutlass.Int32((nt >> 1) << 4)) + cutlass.Int32((nt & 1) * 8)
                pack_lo = _cvt_e4m3x2_f32(s_frag[nt, 0] * p_scale_f, s_frag[nt, 1] * p_scale_f)
                pack_hi = _cvt_e4m3x2_f32(s_frag[nt, 2] * p_scale_f, s_frag[nt, 3] * p_scale_f)
                _st_shared_u16(s_P.iterator + p_off_lo, pack_lo)
                _st_shared_u16(s_P.iterator + (p_off_lo + cutlass.Int32(8 * _BC)), pack_hi)
            cute.arch.sync_warp()

            # PV: single swizzled base + constant-immediate nt stride
            v_stage_off = warp_v_base + curr * cutlass.Int32(stage_v_bytes)
            a0, a1, a2, a3 = _ldmatrix_x4(s_P.iterator + warp_p_base + _swizzle_off(lane & cutlass.Int32(15), lane & cutlass.Int32(16), _BC))

            v_base_stage = v_stage_off + _swizzle_off(lane & cutlass.Int32(7), (lane & cutlass.Int32(8)) << cutlass.Int32(1), _BC)
            for nt in cutlass.range_constexpr(n_pv_tiles):
                b0, b1 = _ldmatrix_x2(s_V.iterator + (v_base_stage + cutlass.Int32(nt * 8 * _BC)))
                pv_acc[nt, 0], pv_acc[nt, 1], pv_acc[nt, 2], pv_acc[nt, 3] = mma_m16n8k32_fp8_f32(
                    pv_acc[nt, 0], pv_acc[nt, 1], pv_acc[nt, 2], pv_acc[nt, 3],
                    a0, a1, a2, a3,
                    b0, b1,
                )

            if cutlass.const_expr(stages == 1):
                cute.arch.sync_warp()
                if it + cutlass.Int32(1) < n_kv_tiles:
                    _issue_decode_kv_stage(
                        s_K, s_V, K_pool_u8, V_pool_u8, block_table,
                        b, h_kv, num_kv_heads, max_blocks, page_size, page_bc_ratio,
                        warp_k_base, warp_v_base, lane, cutlass.Int32(0), kv_tile + cutlass.Int32(1),
                        head_dim,
                    )
                    cute.arch.cp_async_commit_group()
            else:
                curr = curr ^ cutlass.Int32(1)
                nxt = nxt ^ cutlass.Int32(1)
                cute.arch.sync_warp()

            it = it + cutlass.Int32(1)

        # Epilogue
        Vsc_base = cutlass.Int64(h_kv) * cutlass.Int64(head_dim)
        if num_splits == cutlass.Int32(1):
            inv_l_lo = cutlass.Float32(0.0)
            if l_lo > cutlass.Float32(0.0):
                inv_l_lo = div_rn_f32(cutlass.Float32(_INV_P_SCALE_F32), l_lo)
            inv_l_hi = cutlass.Float32(0.0)
            if l_hi > cutlass.Float32(0.0):
                inv_l_hi = div_rn_f32(cutlass.Float32(_INV_P_SCALE_F32), l_hi)

            o_lo_base = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_lo)) * cutlass.Int64(head_dim)
            o_hi_base = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_hi)) * cutlass.Int64(head_dim)
            for nt in cutlass.range_constexpr(n_pv_tiles):
                n_col = cutlass.Int32(nt * 8) + (tid_g << cutlass.Int32(1))
                vs0 = V_chan_scale_f32[Vsc_base + cutlass.Int64(n_col)]
                vs1 = V_chan_scale_f32[Vsc_base + cutlass.Int64(n_col + cutlass.Int32(1))]
                if m_row_lo < gqa_group:
                    pack_lo = f32x2_to_bf16x2(
                        pv_acc[nt, 0] * (inv_l_lo * vs0),
                        pv_acc[nt, 1] * (inv_l_lo * vs1),
                    )
                    _st_global_u32(O_u16.iterator + o_lo_base + cutlass.Int64(n_col), pack_lo)
                if m_row_hi < gqa_group:
                    pack_hi = f32x2_to_bf16x2(
                        pv_acc[nt, 2] * (inv_l_hi * vs0),
                        pv_acc[nt, 3] * (inv_l_hi * vs1),
                    )
                    _st_global_u32(O_u16.iterator + o_hi_base + cutlass.Int64(n_col), pack_hi)
        else:
            off_lo = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_lo)) * cutlass.Int64(num_splits) + cutlass.Int64(split_id)
            off_hi = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_hi)) * cutlass.Int64(num_splits) + cutlass.Int64(split_id)
            if m_row_lo < gqa_group and tid_g == cutlass.Int32(0):
                M_partial[off_lo] = m_lo
                L_partial[off_lo] = l_lo
            if m_row_hi < gqa_group and tid_g == cutlass.Int32(0):
                M_partial[off_hi] = m_hi
                L_partial[off_hi] = l_hi

            o_part_lo = off_lo * cutlass.Int64(head_dim)
            o_part_hi = off_hi * cutlass.Int64(head_dim)
            for nt in cutlass.range_constexpr(n_pv_tiles):
                n_col = cutlass.Int32(nt * 8) + (tid_g << cutlass.Int32(1))
                if m_row_lo < gqa_group:
                    O_partial[o_part_lo + cutlass.Int64(n_col)] = pv_acc[nt, 0]
                    O_partial[o_part_lo + cutlass.Int64(n_col + cutlass.Int32(1))] = pv_acc[nt, 1]
                if m_row_hi < gqa_group:
                    O_partial[o_part_hi + cutlass.Int64(n_col)] = pv_acc[nt, 2]
                    O_partial[o_part_hi + cutlass.Int64(n_col + cutlass.Int32(1))] = pv_acc[nt, 3]

            # Fused last-CTA atomic reduction across all num_splits splits
            if has_sync != cutlass.Int32(0):
                cute.arch.fence_acq_rel_gpu()
                cute.arch.sync_warp()

                o_acc = cute.make_rmem_tensor((k_per_lane,), cutlass.Float32)
                g_end = gqa_group - g_base
                if g_end > cutlass.Int32(16):
                    g_end = cutlass.Int32(16)

                g_off = cutlass.Int32(0)
                while g_off < g_end:
                    h_q = h_kv * gqa_group + g_base + g_off
                    bhq_idx = cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q)
                    prev = cutlass.Int32(0)
                    if lane == cutlass.Int32(0):
                        prev = cute.arch.atomic_add(
                            sync_counter.iterator + bhq_idx,
                            cutlass.Int32(1),
                            sem="acq_rel",
                            scope="gpu",
                        )
                    prev_bcast = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(prev), cutlass.Int32(0)))
                    if prev_bcast + cutlass.Int32(1) == target_counter:
                        cute.arch.fence_acq_rel_gpu()
                        off_bhq = bhq_idx * cutlass.Int64(num_splits)

                        m_final = neg_inf
                        sk = cutlass.Int32(0)
                        while sk < num_splits:
                            mk = M_partial[off_bhq + cutlass.Int64(sk)]
                            if mk > m_final:
                                m_final = mk
                            sk = sk + cutlass.Int32(1)

                        for i in cutlass.range_constexpr(k_per_lane):
                            o_acc[i] = cutlass.Float32(0.0)
                        l_final = cutlass.Float32(0.0)

                        sk = cutlass.Int32(0)
                        while sk < num_splits:
                            mk = M_partial[off_bhq + cutlass.Int64(sk)]
                            lk = L_partial[off_bhq + cutlass.Int64(sk)]
                            if lk > cutlass.Float32(0.0):
                                alpha = ex2_approx_f32(mk - m_final)
                                l_final = l_final + alpha * lk
                                o_k_base = (off_bhq + cutlass.Int64(sk)) * cutlass.Int64(head_dim)
                                for i in cutlass.range_constexpr(k_per_lane):
                                    d = cutlass.Int32(i * 32) + lane
                                    o_acc[i] = o_acc[i] + alpha * O_partial[o_k_base + cutlass.Int64(d)]
                            sk = sk + cutlass.Int32(1)

                        inv_l = cutlass.Float32(0.0)
                        if l_final > cutlass.Float32(0.0):
                            inv_l = div_rn_f32(cutlass.Float32(_INV_P_SCALE_F32), l_final)

                        o_row_base = bhq_idx * cutlass.Int64(head_dim)
                        for i in cutlass.range_constexpr(k_per_lane):
                            d = cutlass.Int32(i * 32) + lane
                            factor = inv_l * V_chan_scale_f32[Vsc_base + cutlass.Int64(d)]
                            O_u16[o_row_base + cutlass.Int64(d)] = f32_to_bf16_u16(o_acc[i] * factor)

                    g_off = g_off + cutlass.Int32(1)

    cute.arch.barrier()
    if pdl != cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


@cute.jit
def mxfp8_decode_paged_d32_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    block_table: cute.Tensor,
    seq_lens: cute.Tensor,
    O_u16: cute.Tensor,
    M_partial: cute.Tensor,
    L_partial: cute.Tensor,
    O_partial: cute.Tensor,
    sync_counter: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    num_splits: cutlass.Int32,
    target_counter: cutlass.Int32,
    has_sync: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_decode_paged_kernel(
        Q_u32, Qs_u8, K_pool_u8, K_chan_scale_u8, V_pool_u8, V_chan_scale_f32,
        block_table, seq_lens, O_u16, M_partial, L_partial, O_partial, sync_counter,
        batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
        has_sync, page_size, softmax_scale_log2, pdl,
        32, 4, 2,
    ).launch(grid=[grid_x, num_splits, 1], block=[128, 1, 1], stream=stream, use_pdl=True)


@cute.jit
def mxfp8_decode_paged_d64_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    block_table: cute.Tensor,
    seq_lens: cute.Tensor,
    O_u16: cute.Tensor,
    M_partial: cute.Tensor,
    L_partial: cute.Tensor,
    O_partial: cute.Tensor,
    sync_counter: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    num_splits: cutlass.Int32,
    target_counter: cutlass.Int32,
    has_sync: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_decode_paged_kernel(
        Q_u32, Qs_u8, K_pool_u8, K_chan_scale_u8, V_pool_u8, V_chan_scale_f32,
        block_table, seq_lens, O_u16, M_partial, L_partial, O_partial, sync_counter,
        batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
        has_sync, page_size, softmax_scale_log2, pdl,
        64, 4, 2,
    ).launch(grid=[grid_x, num_splits, 1], block=[128, 1, 1], stream=stream, use_pdl=True)


@cute.jit
def mxfp8_decode_paged_d128_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    block_table: cute.Tensor,
    seq_lens: cute.Tensor,
    O_u16: cute.Tensor,
    M_partial: cute.Tensor,
    L_partial: cute.Tensor,
    O_partial: cute.Tensor,
    sync_counter: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    num_splits: cutlass.Int32,
    target_counter: cutlass.Int32,
    has_sync: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_decode_paged_kernel(
        Q_u32, Qs_u8, K_pool_u8, K_chan_scale_u8, V_pool_u8, V_chan_scale_f32,
        block_table, seq_lens, O_u16, M_partial, L_partial, O_partial, sync_counter,
        batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
        has_sync, page_size, softmax_scale_log2, pdl,
        128, 2, 2,
    ).launch(grid=[grid_x, num_splits, 1], block=[64, 1, 1], stream=stream, use_pdl=True)


@cute.jit
def mxfp8_decode_paged_d256_sm120(
    Q_u32: cute.Tensor,
    Qs_u8: cute.Tensor,
    K_pool_u8: cute.Tensor,
    K_chan_scale_u8: cute.Tensor,
    V_pool_u8: cute.Tensor,
    V_chan_scale_f32: cute.Tensor,
    block_table: cute.Tensor,
    seq_lens: cute.Tensor,
    O_u16: cute.Tensor,
    M_partial: cute.Tensor,
    L_partial: cute.Tensor,
    O_partial: cute.Tensor,
    sync_counter: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    num_splits: cutlass.Int32,
    target_counter: cutlass.Int32,
    has_sync: cutlass.Int32,
    page_size: cutlass.Int32,
    softmax_scale_log2: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_decode_paged_kernel(
        Q_u32, Qs_u8, K_pool_u8, K_chan_scale_u8, V_pool_u8, V_chan_scale_f32,
        block_table, seq_lens, O_u16, M_partial, L_partial, O_partial, sync_counter,
        batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
        has_sync, page_size, softmax_scale_log2, pdl,
        256, 2, 1,
    ).launch(grid=[grid_x, num_splits, 1], block=[64, 1, 1], stream=stream, use_pdl=True)
