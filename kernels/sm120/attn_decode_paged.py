"""SM120 (RTX 5090 / sm_120a) CuTe-DSL MXFP8 paged-KV single-token decode kernels (Round 2).

AOT-compiled to .o/.cubin with --enable-tvm-ffi and use_tvm_ffi_env_stream=True.
CTA-Cooperative Split-KV architecture (1 work unit per CTA -> 100% SM utilization across all 170 SMs):
  - D=32  : 2 cooperative warps/CTA, Bc=32, stages=3, zero-SMEM P (12.0 KiB smem, 4+ CTAs/SM)
  - D=64  : 2 cooperative warps/CTA, Bc=32, stages=3, zero-SMEM P (24.0 KiB smem, 4 CTAs/SM)
  - D=128 : 2 cooperative warps/CTA, Bc=32, stages=3, zero-SMEM P (48.0 KiB smem, 2 CTAs/SM -> 512 warps!)
  - D=256 : 1 warp/CTA,              Bc=32, stages=2, zero-SMEM P + swizzled s_Q (36.0 KiB smem, 2 CTAs/SM)

Round-2 SM120 optimizations (100% lossless):
  - 2-warp cooperative strided split-KV (step=2): both warps simultaneously read both 32-token halves
    of every 64-token page (100% L2 128B-line utilization on V_pool + 2x warp-level DRAM MLP across all 170 SMs)
    with zero CTA barriers in the KV loop and zero-extra-SMEM aliased cross-warp reduction in epilogue
  - Row-major rmem fragment layouts (stride=(4, 1))
  - Outer-kb QK MMA ordering (eliminates accumulator RAW hazards)
  - Hoisted thread-specific K/V pool bases, strides, block_table row base, and 32-bit SMEM stage ring
  - True warp-uniform branch skip on pv_acc rescale (prevents ptxas if-conversion of 64/128 FMULs)
  - cluster=[1, 1, 1] GPC spreading across all 12 GPCs on RTX 5090

Never add `from __future__ import annotations` in this module.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from kernels.common.epilogue import ldmatrix_x4, ldg32_nc, lds_f32, sts_f32
from kernels.common.mma_sm120 import (
    ex2_approx_f32,
    f32_to_bf16_u16,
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
    shfl_idx_u32,
    u32_as_float,
)
from kernels.common.sync import (
    pdl_launch_dependents_fence,
    pdl_wait_fence,
)

_BC = 32
_P_EXP_BIAS_F32 = 8.0
_INV_P_SCALE_F32 = 1.0 / 256.0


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
def _warp_any_eq(a: cutlass.Int32, b: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """Warp-uniform vote.sync.any(a == b) proving warp uniformity to ptxas (eliminates BRA.DIV)."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(a).ir_value(loc=loc, ip=ip),
            cutlass.Int32(b).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p, p_any;\n"
        "  setp.eq.s32 p, $1, $2;\n"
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
def _advance_page_cursor(
    pf_page: cutlass.Int32,
    pf_in_tile: cutlass.Int32,
    page_bc_ratio: cutlass.Int32,
    step: cutlass.Constexpr[int],
):
    """Division-free incremental page cursor supporting step=1 (W=1) and step=2 (W=2 coop)."""
    if cutlass.const_expr(step == 1):
        pf_in_tile = pf_in_tile + cutlass.Int32(1)
        if pf_in_tile == page_bc_ratio:
            pf_in_tile = cutlass.Int32(0)
            pf_page = pf_page + cutlass.Int32(1)
        return pf_page, pf_in_tile
    else:
        if page_bc_ratio == cutlass.Int32(1):
            pf_page = pf_page + cutlass.Int32(2)
        else:
            pf_in_tile = pf_in_tile + cutlass.Int32(2)
            if pf_in_tile >= page_bc_ratio:
                pf_in_tile = pf_in_tile - page_bc_ratio
                pf_page = pf_page + cutlass.Int32(1)
        return pf_page, pf_in_tile


@cute.jit
def _issue_decode_kv_stage_ptrs(
    k_dst0: cutlass.Uint32,
    v_dst0: cutlass.Uint32,
    k_thread_base: cutlass.Uint64,
    v_thread_base: cutlass.Uint64,
    bt_row_base: cutlass.Uint64,
    k_page_stride: cutlass.Int64,
    k_tile_stride: cutlass.Int64,
    v_page_stride: cutlass.Int64,
    k_src_step: cutlass.Uint64,
    v_src_step: cutlass.Uint64,
    page_outer: cutlass.Int32,
    page_inner: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
):
    """Hoisted-pointer 16B cp.async.cg K+V tile load for 1 warp."""
    k_chunks_per_row = head_dim // 16
    k_s_step = 32 // k_chunks_per_row  # D=32:16, D=64:8, D=128:4, D=256:2
    k_iters = _BC // k_s_step          # D=32:2,  D=64:4, D=128:8, D=256:16
    v_iters = head_dim // 16           # v_d_step = 16 -> +512 B/iter

    slot = cutlass.Int32(ldg32_nc(bt_row_base + cutlass.Uint64(cutlass.Int64(page_outer) << cutlass.Int64(2))))

    k_src = k_thread_base + cutlass.Uint64(
        cutlass.Int64(slot) * k_page_stride + cutlass.Int64(page_inner) * k_tile_stride
    )
    if cutlass.const_expr(head_dim <= 64):
        k_dst = k_dst0
        for _ in cutlass.range_constexpr(k_iters):
            _cp_async_cg_16_u32(k_dst, k_src)
            k_dst = k_dst + cutlass.Uint32(512)
            k_src = k_src + k_src_step
    elif cutlass.const_expr(head_dim == 128):
        # k_s0 in 0..3 (bit 2 == 0) and k_stage_base % 1024 == 0 -> XOR bit 6 + ki*512 is exact
        k_dst_odd = k_dst0 ^ cutlass.Uint32(64)
        for ki in cutlass.range_constexpr(k_iters):
            if cutlass.const_expr((ki & 1) == 0):
                _cp_async_cg_16_u32(k_dst0 + cutlass.Uint32(ki * 512), k_src)
            else:
                _cp_async_cg_16_u32(k_dst_odd + cutlass.Uint32(ki * 512), k_src)
            k_src = k_src + k_src_step
    else:
        # D=256: k_s0 in 0..1 (bits 1..2 == 0) and k_stage_base % 1024 == 0 -> XOR (ki&3)<<5 + ki*512 is exact
        for ki in cutlass.range_constexpr(k_iters):
            k_dst = (k_dst0 ^ cutlass.Uint32((ki & 3) << 5)) + cutlass.Uint32(ki * 512)
            _cp_async_cg_16_u32(k_dst, k_src)
            k_src = k_src + k_src_step

    v_src = v_thread_base + cutlass.Uint64(
        cutlass.Int64(slot) * v_page_stride + cutlass.Int64(page_inner << cutlass.Int32(5))
    )
    v_dst = v_dst0
    for _ in cutlass.range_constexpr(v_iters):
        _cp_async_cg_16_u32(v_dst, v_src)
        v_dst = v_dst + cutlass.Uint32(512)
        v_src = v_src + v_src_step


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
    n_qk_pairs = n_qk_tiles // 2
    n_pv_tiles = head_dim // 8
    n_pv_pairs = n_pv_tiles // 2
    n_scale_words = (n_kblk + 3) // 4
    k_per_lane = head_dim // 32

    stage_k_bytes = _BC * head_dim
    stage_v_bytes = head_dim * _BC
    warp_k_bytes = stages * stage_k_bytes
    warp_v_bytes = stages * stage_v_bytes
    use_smem_q = head_dim == 256
    q_bytes = 16 * head_dim

    # Zero-SMEM P & aliased cross-warp reduction (reuses s_K after KV loop):
    # D=32: 12 KiB; D=64: 24 KiB; D=128: 48 KiB (2 CTAs/SM, 2 coop warps); D=256: 36 KiB (2 CTAs/SM, 1 warp).
    smem = cutlass.utils.SmemAllocator()
    s_K = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((num_warps * warp_k_bytes,)), byte_alignment=1024)
    s_V = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((num_warps * warp_v_bytes,)), byte_alignment=1024)
    s_Q = s_K
    if cutlass.const_expr(use_smem_q):
        s_Q = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((q_bytes,)), byte_alignment=1024)

    s_K_base = cutlass.Uint32(s_K.iterator.toint())
    s_V_base = cutlass.Uint32(s_V.iterator.toint())
    s_Q_base = cutlass.Uint32(s_Q.iterator.toint())
    v_k_delta = s_V_base - s_K_base

    warp = cutlass.Int32(0)
    lane = tidx
    if cutlass.const_expr(num_warps > 1):
        warp = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
    row = lane >> cutlass.Int32(2)
    tid_g = lane & cutlass.Int32(3)

    gqa_group = num_q_heads // num_kv_heads
    q_groups_per_kv = (gqa_group + cutlass.Int32(15)) >> cutlass.Int32(4)
    total_wu = batch * num_kv_heads * q_groups_per_kv
    wu_id = bidx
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

        # Compute split KV-tile bounds (CTA-uniform; never early-return on empty split)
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

        # Per-warp tile count for strided cooperative split-KV (step = num_warps)
        warp_tiles = n_kv_tiles
        if cutlass.const_expr(num_warps == 2):
            warp_tiles = cutlass.Int32(0)
            if n_kv_tiles > warp:
                warp_tiles = (n_kv_tiles + cutlass.Int32(1) - warp) >> cutlass.Int32(1)

        warp_k_base = s_K_base + cutlass.Uint32(warp * cutlass.Int32(warp_k_bytes))

        # Loop-invariant ldmatrix.x4 coordinates
        b_r16 = (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
        b_c32 = (lane & cutlass.Int32(8)) << cutlass.Int32(1)
        k_base0 = _swizzle_off(b_r16, b_c32, head_dim)
        v_base0 = _swizzle_off(b_r16, b_c32, _BC)

        # Row-major rmem layouts (stride=(4, 1))
        qfrag_k = 1 if use_smem_q else n_kblk
        qfrag = cute.make_rmem_tensor(cute.make_layout((qfrag_k, 4), stride=(4, 1)), cutlass.Uint32)
        if cutlass.const_expr(use_smem_q):
            Q_batch_addr = cutlass.Uint64(Q_u32.iterator.toint()) + cutlass.Uint64(
                cutlass.Int64(b) * cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim)
            )
            q_ops = (16 * head_dim) // 16
            q_chunks = head_dim // 16
            q_r_step = 32 // q_chunks  # 2 rows/iter
            q_iters = q_ops // 32
            qr0 = lane // cutlass.Int32(q_chunks)
            qc0 = (lane & cutlass.Int32(q_chunks - 1)) << cutlass.Int32(4)
            q_dst0 = s_Q_base + cutlass.Uint32(_swizzle_off(qr0, qc0, head_dim))
            for qi in cutlass.range_constexpr(q_iters):
                qr = qr0 + cutlass.Int32(qi * q_r_step)
                q_dst = (q_dst0 ^ cutlass.Uint32((qi & 3) << 5)) + cutlass.Uint32(qi * 512)
                if g_base + qr < gqa_group:
                    hq = h_kv * gqa_group + g_base + qr
                    q_src = Q_batch_addr + cutlass.Uint64(cutlass.Int64(hq) * cutlass.Int64(head_dim) + cutlass.Int64(qc0))
                    _cp_async_cg_16_u32(q_dst, q_src)
                else:
                    _zero_shared_16_u32(q_dst)
        else:
            q_m_lo = g_base + row
            q_m_hi = q_m_lo + cutlass.Int32(8)
            q_hq_lo = h_kv * gqa_group + q_m_lo
            q_hq_hi = q_hq_lo + cutlass.Int32(8)
            Q_batch_u32 = cutlass.Int64(b) * cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 4)
            q_lo_off = Q_batch_u32 + cutlass.Int64(q_hq_lo) * cutlass.Int64(head_dim // 4)
            q_hi_off = Q_batch_u32 + cutlass.Int64(q_hq_hi) * cutlass.Int64(head_dim // 4)
            for kb in cutlass.range_constexpr(n_kblk):
                k4_lo = cutlass.Int64(kb * 8) + cutlass.Int64(tid_g)
                k4_hi = k4_lo + cutlass.Int64(4)
                q0 = cutlass.Uint32(0)
                q2 = cutlass.Uint32(0)
                if q_m_lo < gqa_group:
                    q0 = Q_u32[q_lo_off + k4_lo]
                    q2 = Q_u32[q_lo_off + k4_hi]
                q1 = cutlass.Uint32(0)
                q3 = cutlass.Uint32(0)
                if q_m_hi < gqa_group:
                    q1 = Q_u32[q_hi_off + k4_lo]
                    q3 = Q_u32[q_hi_off + k4_hi]
                qfrag[kb, 0] = q0
                qfrag[kb, 1] = q1
                qfrag[kb, 2] = q2
                qfrag[kb, 3] = q3

        # Vectorized Q scales [B, H_kv, D/32] and global K channel scales [H_kv, D/32]
        qs_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
        ks_w = cute.make_rmem_tensor((n_scale_words,), cutlass.Uint32)
        Qs_addr = cutlass.Uint64(Qs_u8.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(b) * cutlass.Int64(num_kv_heads) + cutlass.Int64(h_kv)) * cutlass.Int64(n_kblk)
        )
        Ksc_addr = cutlass.Uint64(K_chan_scale_u8.iterator.toint()) + cutlass.Uint64(
            cutlass.Int64(h_kv) * cutlass.Int64(n_kblk)
        )
        if cutlass.const_expr(head_dim == 32):
            qs_w[0] = _ldg_nc_u8(Qs_addr)
            ks_w[0] = _ldg_nc_u8(Ksc_addr)
        elif cutlass.const_expr(head_dim == 64):
            qs_w[0] = _ldg_nc_u16(Qs_addr)
            ks_w[0] = _ldg_nc_u16(Ksc_addr)
        elif cutlass.const_expr(head_dim == 128):
            qs_w[0] = ldg32_nc(Qs_addr)
            ks_w[0] = ldg32_nc(Ksc_addr)
        else:
            qs_w[0] = ldg32_nc(Qs_addr)
            qs_w[1] = ldg32_nc(Qs_addr + cutlass.Uint64(4))
            ks_w[0] = ldg32_nc(Ksc_addr)
            ks_w[1] = ldg32_nc(Ksc_addr + cutlass.Uint64(4))

        # Hoisted K/V pool thread bases, strides, and block_table row pointer
        k_chunks_per_row = head_dim // 16
        k_s_step = 32 // k_chunks_per_row
        k_s0 = lane // cutlass.Int32(k_chunks_per_row)
        k_d0 = (lane & cutlass.Int32(k_chunks_per_row - 1)) << cutlass.Int32(4)
        k_dst_rel = cutlass.Uint32(_swizzle_off(k_s0, k_d0, head_dim))

        v_d0 = lane >> cutlass.Int32(1)
        v_s0 = (lane & cutlass.Int32(1)) << cutlass.Int32(4)
        v_dst_rel = cutlass.Uint32(_swizzle_off(v_d0, v_s0, _BC))

        kv_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(head_dim)
        k_page_stride = cutlass.Int64(page_size) * kv_row_stride
        k_tile_stride = cutlass.Int64(_BC) * kv_row_stride
        k_src_step = cutlass.Uint64(cutlass.Int64(k_s_step) * kv_row_stride)
        k_thread_base = cutlass.Uint64(K_pool_u8.iterator.toint()) + cutlass.Uint64(
            cutlass.Int64(h_kv * cutlass.Int32(head_dim)) + cutlass.Int64(k_s0) * kv_row_stride + cutlass.Int64(k_d0)
        )

        v_d_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(page_size)
        v_page_stride = cutlass.Int64(head_dim) * v_d_stride
        v_src_step = cutlass.Uint64(cutlass.Int64(16) * v_d_stride)
        v_thread_base = cutlass.Uint64(V_pool_u8.iterator.toint()) + cutlass.Uint64(
            cutlass.Int64(h_kv) * cutlass.Int64(page_size) + cutlass.Int64(v_d0) * v_d_stride + cutlass.Int64(v_s0)
        )
        bt_row_base = cutlass.Uint64(block_table.iterator.toint()) + cutlass.Uint64(
            (cutlass.Int64(b) * cutlass.Int64(max_blocks)) << cutlass.Int64(2)
        )

        s_frag = cute.make_rmem_tensor(cute.make_layout((n_qk_tiles, 4), stride=(4, 1)), cutlass.Float32)
        pv_acc = cute.make_rmem_tensor(cute.make_layout((n_pv_tiles, 4), stride=(4, 1)), cutlass.Float32)
        m_lo = neg_inf
        m_hi = neg_inf
        l_lo = cutlass.Float32(0.0)
        l_hi = cutlass.Float32(0.0)
        for nt in cutlass.range_constexpr(n_pv_tiles):
            pv_acc[nt, 0] = cutlass.Float32(0.0)
            pv_acc[nt, 1] = cutlass.Float32(0.0)
            pv_acc[nt, 2] = cutlass.Float32(0.0)
            pv_acc[nt, 3] = cutlass.Float32(0.0)

        # Incremental division-free page cursor initialized once per warp
        my_first_tile = kv_tile_start + warp
        pf_page = cutlass.Int32(0)
        pf_in_tile = cutlass.Int32(0)
        if warp_tiles > cutlass.Int32(0):
            pf_page = my_first_tile // page_bc_ratio
            pf_in_tile = my_first_tile - pf_page * page_bc_ratio

        # 32-bit SMEM stage ring pointers (s_V stage = s_K stage + v_k_delta saves 3 regs)
        k_st_cur = warp_k_base
        k_st_nxt = warp_k_base + cutlass.Uint32(stage_k_bytes)
        k_st_pf = warp_k_base + cutlass.Uint32(2 * stage_k_bytes)

        if cutlass.const_expr(stages == 3):
            if cutlass.const_expr(use_smem_q):
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_warp()
            if warp_tiles > cutlass.Int32(0):
                _issue_decode_kv_stage_ptrs(
                    k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                    k_thread_base, v_thread_base, bt_row_base,
                    k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                    pf_page, pf_in_tile, head_dim,
                )
                cute.arch.cp_async_commit_group()
                pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, num_warps)

                if cutlass.Int32(1) < warp_tiles:
                    _issue_decode_kv_stage_ptrs(
                        k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, bt_row_base,
                        k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                        pf_page, pf_in_tile, head_dim,
                    )
                    pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, num_warps)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
                cute.arch.sync_warp()
        else:
            # 2-stage prologue (D=256): fuse s_Q + tile 0 into 1 wait+sync_warp!
            if warp_tiles > cutlass.Int32(0):
                _issue_decode_kv_stage_ptrs(
                    k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                    k_thread_base, v_thread_base, bt_row_base,
                    k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                    pf_page, pf_in_tile, head_dim,
                )
                pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, num_warps)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()

        q_ldm_base0 = cutlass.Uint32(0)
        if cutlass.const_expr(use_smem_q):
            q_ldm_base0 = cutlass.Uint32(_swizzle_off(lane & cutlass.Int32(15), lane & cutlass.Int32(16), head_dim))

        my_it = cutlass.Int32(0)
        kv_tile = my_first_tile
        while my_it < warp_tiles:
            if cutlass.const_expr(stages == 3):
                if my_it + cutlass.Int32(2) < warp_tiles:
                    _issue_decode_kv_stage_ptrs(
                        k_st_pf + k_dst_rel, k_st_pf + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, bt_row_base,
                        k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                        pf_page, pf_in_tile, head_dim,
                    )
                    pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, num_warps)
                cute.arch.cp_async_commit_group()
            else:
                if my_it + cutlass.Int32(1) < warp_tiles:
                    _issue_decode_kv_stage_ptrs(
                        k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, bt_row_base,
                        k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                        pf_page, pf_in_tile, head_dim,
                    )
                    pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, num_warps)
                cute.arch.cp_async_commit_group()

            # QK with OUTER-kb, INNER-np ordering (eliminates accumulator RAW hazards)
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

            # Last KV tile tail masking (true warp-uniform branch, zero BRA.DIV: skipped on 98%+ of tiles)
            if _warp_any_eq(kv_tile, n_kv_tiles_total - cutlass.Int32(1)) != cutlass.Int32(0):
                _no_ifcvt_fence()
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

            # Online softmax (warp-scoped) + true branch rescale skip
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

            if cutlass.const_expr(stages == 3):
                cute.arch.cp_async_wait_group(1)
                cute.arch.sync_warp()
                k_tmp = k_st_cur
                k_st_cur = k_st_nxt
                k_st_nxt = k_st_pf
                k_st_pf = k_tmp
            else:
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_warp()
                k_tmp = k_st_cur
                k_st_cur = k_st_nxt
                k_st_nxt = k_tmp

            my_it = my_it + cutlass.Int32(1)
            kv_tile = kv_tile + cutlass.Int32(num_warps)

        if cutlass.const_expr(stages == 3):
            if warp_tiles > cutlass.Int32(0):
                cute.arch.cp_async_wait_group(0)

        # CTA-cooperative 2-warp reduction in aliased s_K (zero extra SMEM, bank-conflict-free)
        if cutlass.const_expr(num_warps == 2):
            cute.arch.barrier()
            if warp == cutlass.Int32(1):
                if tid_g == cutlass.Int32(0):
                    sts_f32(s_K_base + cutlass.Uint32(row << cutlass.Int32(2)), m_lo)
                    sts_f32(s_K_base + cutlass.Uint32((row + cutlass.Int32(8)) << cutlass.Int32(2)), m_hi)
                    sts_f32(s_K_base + cutlass.Uint32(64 + (row << cutlass.Int32(2))), l_lo)
                    sts_f32(s_K_base + cutlass.Uint32(64 + ((row + cutlass.Int32(8)) << cutlass.Int32(2))), l_hi)
                lane_off = s_K_base + cutlass.Uint32(128) + cutlass.Uint32(lane << cutlass.Int32(2))
                for nt in cutlass.range_constexpr(n_pv_tiles):
                    off = lane_off + cutlass.Uint32(nt * 512)
                    sts_f32(off, pv_acc[nt, 0])
                    sts_f32(off + cutlass.Uint32(128), pv_acc[nt, 1])
                    sts_f32(off + cutlass.Uint32(256), pv_acc[nt, 2])
                    sts_f32(off + cutlass.Uint32(384), pv_acc[nt, 3])
            cute.arch.barrier()

            if warp == cutlass.Int32(0):
                m1_lo = lds_f32(s_K_base + cutlass.Uint32(row << cutlass.Int32(2)))
                m1_hi = lds_f32(s_K_base + cutlass.Uint32((row + cutlass.Int32(8)) << cutlass.Int32(2)))
                l1_lo = lds_f32(s_K_base + cutlass.Uint32(64 + (row << cutlass.Int32(2))))
                l1_hi = lds_f32(s_K_base + cutlass.Uint32(64 + ((row + cutlass.Int32(8)) << cutlass.Int32(2))))

                m_new_lo = fmax_f32(m_lo, m1_lo)
                a0_lo = cutlass.Float32(0.0)
                if l_lo > cutlass.Float32(0.0):
                    a0_lo = cutlass.Float32(1.0)
                    if m_lo < m_new_lo:
                        a0_lo = ex2_approx_f32((m_lo - m_new_lo) * softmax_scale_log2)
                a1_lo = cutlass.Float32(0.0)
                if l1_lo > cutlass.Float32(0.0):
                    a1_lo = cutlass.Float32(1.0)
                    if m1_lo < m_new_lo:
                        a1_lo = ex2_approx_f32((m1_lo - m_new_lo) * softmax_scale_log2)
                m_lo = m_new_lo
                l_lo = l_lo * a0_lo + l1_lo * a1_lo

                m_new_hi = fmax_f32(m_hi, m1_hi)
                a0_hi = cutlass.Float32(0.0)
                if l_hi > cutlass.Float32(0.0):
                    a0_hi = cutlass.Float32(1.0)
                    if m_hi < m_new_hi:
                        a0_hi = ex2_approx_f32((m_hi - m_new_hi) * softmax_scale_log2)
                a1_hi = cutlass.Float32(0.0)
                if l1_hi > cutlass.Float32(0.0):
                    a1_hi = cutlass.Float32(1.0)
                    if m1_hi < m_new_hi:
                        a1_hi = ex2_approx_f32((m1_hi - m_new_hi) * softmax_scale_log2)
                m_hi = m_new_hi
                l_hi = l_hi * a0_hi + l1_hi * a1_hi

                lane_off = s_K_base + cutlass.Uint32(128) + cutlass.Uint32(lane << cutlass.Int32(2))
                for nt in cutlass.range_constexpr(n_pv_tiles):
                    off = lane_off + cutlass.Uint32(nt * 512)
                    o1_0 = lds_f32(off)
                    o1_1 = lds_f32(off + cutlass.Uint32(128))
                    o1_2 = lds_f32(off + cutlass.Uint32(256))
                    o1_3 = lds_f32(off + cutlass.Uint32(384))
                    pv_acc[nt, 0] = pv_acc[nt, 0] * a0_lo + o1_0 * a1_lo
                    pv_acc[nt, 1] = pv_acc[nt, 1] * a0_lo + o1_1 * a1_lo
                    pv_acc[nt, 2] = pv_acc[nt, 2] * a0_hi + o1_2 * a1_hi
                    pv_acc[nt, 3] = pv_acc[nt, 3] * a0_hi + o1_3 * a1_hi

        # Epilogue (executed by warp 0 only; compute m_row/h_q here so never live across KV loop)
        if warp == cutlass.Int32(0):
            m_row_lo = g_base + row
            m_row_hi = m_row_lo + cutlass.Int32(8)
            h_q_lo = h_kv * gqa_group + m_row_lo
            h_q_hi = h_q_lo + cutlass.Int32(8)
            Vsc_base = cutlass.Int64(h_kv) * cutlass.Int64(head_dim)
            if num_splits == cutlass.Int32(1):
                inv_l_lo = cutlass.Float32(0.0)
                if l_lo > cutlass.Float32(0.0):
                    inv_l_lo = div_rn_f32(cutlass.Float32(1.0), l_lo)
                inv_l_hi = cutlass.Float32(0.0)
                if l_hi > cutlass.Float32(0.0):
                    inv_l_hi = div_rn_f32(cutlass.Float32(1.0), l_hi)

                o_lo_base = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_lo)) * cutlass.Int64(head_dim)
                o_hi_base = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_hi)) * cutlass.Int64(head_dim)
                for nt in cutlass.range_constexpr(n_pv_tiles):
                    n_col = cutlass.Int32(nt * 8) + (tid_g << cutlass.Int32(1))
                    vs0 = V_chan_scale_f32[Vsc_base + cutlass.Int64(n_col)]
                    vs1 = V_chan_scale_f32[Vsc_base + cutlass.Int64(n_col + cutlass.Int32(1))]
                    if m_row_lo < gqa_group:
                        s0, s1 = mul_rn_f32x2(inv_l_lo, inv_l_lo, vs0, vs1)
                        o0, o1 = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], s0, s1)
                        _st_global_u32(O_u16.iterator + o_lo_base + cutlass.Int64(n_col), f32x2_to_bf16x2(o0, o1))
                    if m_row_hi < gqa_group:
                        s2, s3 = mul_rn_f32x2(inv_l_hi, inv_l_hi, vs0, vs1)
                        o2, o3 = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], s2, s3)
                        _st_global_u32(O_u16.iterator + o_hi_base + cutlass.Int64(n_col), f32x2_to_bf16x2(o2, o3))
            else:
                off_lo = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_lo)) * cutlass.Int64(num_splits) + cutlass.Int64(split_id)
                off_hi = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_hi)) * cutlass.Int64(num_splits) + cutlass.Int64(split_id)
                if m_row_lo < gqa_group and tid_g == cutlass.Int32(0):
                    m_lo_scaled = neg_inf
                    if m_lo != neg_inf:
                        m_lo_scaled = m_lo * softmax_scale_log2
                    M_partial[off_lo] = m_lo_scaled
                    L_partial[off_lo] = l_lo * cutlass.Float32(_INV_P_SCALE_F32)
                if m_row_hi < gqa_group and tid_g == cutlass.Int32(0):
                    m_hi_scaled = neg_inf
                    if m_hi != neg_inf:
                        m_hi_scaled = m_hi * softmax_scale_log2
                    M_partial[off_hi] = m_hi_scaled
                    L_partial[off_hi] = l_hi * cutlass.Float32(_INV_P_SCALE_F32)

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

    if cutlass.const_expr(num_warps > 1):
        cute.arch.barrier()
    else:
        cute.arch.sync_warp()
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
        32, 2, 3,
    ).launch(
        grid=[grid_x, num_splits, 1],
        block=[64, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=8,
        preferred_smem_carveout=100,
    )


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
        64, 2, 3,
    ).launch(
        grid=[grid_x, num_splits, 1],
        block=[64, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=8,
        preferred_smem_carveout=100,
    )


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
        128, 2, 3,
    ).launch(
        grid=[grid_x, num_splits, 1],
        block=[64, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=6,
        preferred_smem_carveout=100,
    )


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
        256, 1, 2,
    ).launch(
        grid=[grid_x, num_splits, 1],
        block=[32, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
        preferred_smem_carveout=100,
    )
