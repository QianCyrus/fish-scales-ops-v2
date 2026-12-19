"""SM120 paged decode MXFP8 core kernel and fixed-split d32..d256 entrypoints."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from kernels.common.epilogue import (
    ldg32_nc,
    ldmatrix_x4,
    lds32,
    lds_f32,
    stg64_u32,
    sts32,
    sts_f32,
)
from kernels.common.mma_sm120 import (
    ex2_approx_f32,
    f32_to_bf16_u16,
    f32x2_to_bf16x2,
    mma_m16n8k32_fp8_f32,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import (
    add_rn_f32x2,
    fma_rn_f32x2,
    fmax_f32,
    mul_rn_f32,
    mul_rn_f32x2,
    shfl_bfly_f32,
    u32_as_float,
)
from kernels.common.sync import (
    pdl_launch_dependents_fence,
    pdl_wait_fence,
    sync_warp,
)
from .attn_decode_ptx import (
    _BC,
    _INV_P_SCALE_F32,
    _advance_page_cursor,
    _ctz_u32,
    _inv_l_gtu_f32,
    _issue_decode_kv_stage_ptrs,
    _ldg128_nc_f32,
    _ldg128_nc_u32,
    _ldg128_noalloc_f32,
    _ldg64_nc_f32,
    _ldg64_noalloc_f32,
    _ldg_f32,
    _ldg_nc_f32,
    _ldg_nc_u16,
    _ldg_nc_u8,
    _ldg_noalloc_f32,
    _lds64_f32,
    _merge_alpha_gtu_f32,
    _no_ifcvt_fence,
    _pack_p_reg_to_a,
    _popc_u32,
    _shfl_idx_f32_sync,
    _softmax_pair_to_fp8_ord,
    _st_global_u32,
    _st_global_u32_addr,
    _stg64_noalloc_f32,
    _stg_noalloc_s32,
    _sts64_f32,
    _swizzle_off,
    _warp_any_eq,
    _warp_any_ne_one_pair,
    _warp_ballot_nz,
    _zero_v_tile_tail_smem_warp,
)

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
    work_table: cute.Tensor,
    plan_header: cute.Tensor,
    partial_stride: cutlass.Int32,
    head_dim: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    stages: cutlass.Constexpr[int],
    use_plan: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    if pdl != cutlass.Int32(0):
        pdl_wait_fence()

    # D=256 uses 2-warp Split-D (each warp owns d_warp=128); D=32/64/128 use 2-warp strided Split-KV.
    split_d = head_dim == 256
    d_warp = head_dim // 2 if split_d else head_dim
    kv_step = 1 if split_d else num_warps

    n_kblk_total = head_dim // 32
    n_kblk_warp = d_warp // 32
    n_qk_tiles = _BC // 8
    n_qk_pairs = n_qk_tiles // 2
    n_pv_tiles_warp = d_warp // 8
    n_pv_pairs_warp = n_pv_tiles_warp // 2

    stage_k_bytes = _BC * d_warp
    stage_v_bytes = d_warp * _BC
    total_k_bytes = num_warps * stages * stage_k_bytes
    total_v_bytes = num_warps * stages * stage_v_bytes

    # Zero-SMEM Q & zero-SMEM P & aliased scratch in s_K:
    # D=32: 12 KiB; D=64: 24 KiB; D=128: 48 KiB (2 CTAs/SM); D=256: 48 KiB (stages=3, 2 CTAs/SM) or 32 KiB (stages=2, 3 CTAs/SM).
    smem = cutlass.utils.SmemAllocator()
    s_K = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((total_k_bytes,)), byte_alignment=1024)
    s_V = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((total_v_bytes,)), byte_alignment=1024)

    s_K_base = cutlass.Uint32(s_K.iterator.toint())
    s_V_base = cutlass.Uint32(s_V.iterator.toint())
    v_k_delta = s_V_base - s_K_base

    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)
    row = lane >> cutlass.Int32(2)
    tid_g = lane & cutlass.Int32(3)

    gqa_group = num_q_heads // num_kv_heads
    page_bc_ratio = page_size >> cutlass.Int32(5)
    neg_inf = u32_as_float(cutlass.Uint32(0xFF800000))
    eff_scale_log2 = softmax_scale_log2
    if softmax_scale_log2 == cutlass.Float32(0.0):
        eff_scale_log2 = cutlass.Float32(1.0)

    is_active_cta = cutlass.Int32(0)
    b = cutlass.Int32(0)
    h_kv = cutlass.Int32(0)
    g_base = cutlass.Int32(0)
    seq_len = cutlass.Int32(0)
    n_kv_tiles_total = cutlass.Int32(0)
    kv_tile_start = cutlass.Int32(0)
    kv_tile_end = cutlass.Int32(0)
    n_kv_tiles = cutlass.Int32(0)
    split_id = cutlass.Int32(0)
    active_splits = cutlass.Int32(1)

    if cutlass.const_expr(use_plan):
        total_ctas = plan_header[cutlass.Int32(0)]
        if bidx < total_ctas:
            wt_addr = cutlass.Uint64(work_table.iterator.toint()) + cutlass.Uint64(cutlass.Int64(bidx) << cutlass.Int64(4))
            w0, w1, w2, _w3 = _ldg128_nc_u32(wt_addr)
            b = cutlass.Int32(w0 & cutlass.Uint32(0xFFFF))
            h_kv = cutlass.Int32((w0 >> cutlass.Uint32(16)) & cutlass.Uint32(0xFF))
            q_grp = cutlass.Int32((w0 >> cutlass.Uint32(24)) & cutlass.Uint32(0xFF))
            g_base = q_grp << cutlass.Int32(4)
            kv_tile_start = cutlass.Int32(w1 & cutlass.Uint32(0xFFFF))
            kv_tile_end = cutlass.Int32((w1 >> cutlass.Uint32(16)) & cutlass.Uint32(0xFFFF))
            n_kv_tiles = kv_tile_end - kv_tile_start
            split_id = cutlass.Int32(w2 & cutlass.Uint32(0xFFFF))
            active_splits = cutlass.Int32((w2 >> cutlass.Uint32(16)) & cutlass.Uint32(0xFFFF))
            seq_len = seq_lens[b]
            if seq_len > cutlass.Int32(0):
                n_kv_tiles_total = (seq_len + cutlass.Int32(_BC - 1)) >> cutlass.Int32(5)
            is_active_cta = cutlass.Int32(1)
    else:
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
            if seq_len > cutlass.Int32(0):
                n_kv_tiles_total = (seq_len + cutlass.Int32(_BC - 1)) >> cutlass.Int32(5)
            # Under self-resetting fused sync (has_sync == 2): enforce >= 4 KV tiles (128 tokens) per active split
            # so short requests (seq_len <= 224) and padded slots (seq_len == 0) collapse to 1 split (zero partials/atomics)
            # and empty splits >= active_splits exit immediately.
            active_splits = num_splits
            if has_sync == cutlass.Int32(2):
                max_useful = n_kv_tiles_total >> cutlass.Int32(2)
                if max_useful <= cutlass.Int32(1):
                    active_splits = cutlass.Int32(1)
                elif max_useful < num_splits:
                    active_splits = max_useful
            if has_sync != cutlass.Int32(2) or split_id < active_splits:
                is_active_cta = cutlass.Int32(1)
                if n_kv_tiles_total > cutlass.Int32(0):
                    if has_sync == cutlass.Int32(2):
                        q_tiles = n_kv_tiles_total // active_splits
                        r_tiles = n_kv_tiles_total - q_tiles * active_splits
                        if split_id < r_tiles:
                            n_kv_tiles = q_tiles + cutlass.Int32(1)
                            kv_tile_start = split_id * n_kv_tiles
                        else:
                            n_kv_tiles = q_tiles
                            kv_tile_start = r_tiles * (q_tiles + cutlass.Int32(1)) + (split_id - r_tiles) * q_tiles
                        kv_tile_end = kv_tile_start + n_kv_tiles
                    else:
                        tiles_per_split = (n_kv_tiles_total + num_splits - cutlass.Int32(1)) // num_splits
                        kv_tile_start = split_id * tiles_per_split
                        kv_tile_end = kv_tile_start + tiles_per_split
                        if kv_tile_end > n_kv_tiles_total:
                            kv_tile_end = n_kv_tiles_total
                        if kv_tile_start > n_kv_tiles_total:
                            kv_tile_start = n_kv_tiles_total
                        n_kv_tiles = kv_tile_end - kv_tile_start

    if True:
        if is_active_cta != cutlass.Int32(0):

            # Per-warp tile count: Split-D shares every tile (step=1); Split-KV strides (step=2)
            warp_tiles = n_kv_tiles
            my_first_tile = kv_tile_start
            if cutlass.const_expr(not split_d):
                my_first_tile = kv_tile_start + warp
                warp_tiles = cutlass.Int32(0)
                if n_kv_tiles > warp:
                    warp_tiles = (n_kv_tiles + cutlass.Int32(1) - warp) >> cutlass.Int32(1)

            # Stage ring base and stride (Split-D uses stage-major [stages, 2, 4096]; Split-KV uses warp-major [2, stages, stage_k_bytes])
            warp_k_base = s_K_base + cutlass.Uint32(warp * cutlass.Int32(stages * stage_k_bytes))
            stage_stride_u32 = cutlass.Uint32(stage_k_bytes)
            peer_delta = cutlass.Uint32(0)
            if cutlass.const_expr(split_d):
                warp_k_base = s_K_base + cutlass.Uint32(warp * cutlass.Int32(stage_k_bytes))
                stage_stride_u32 = cutlass.Uint32(num_warps * stage_k_bytes)
                peer_delta = cutlass.Uint32(stage_k_bytes)
                if warp != cutlass.Int32(0):
                    peer_delta = cutlass.Uint32(0x100000000 - stage_k_bytes)

            # Loop-invariant ldmatrix.x4 coordinates
            b_r16 = (lane & cutlass.Int32(7)) + ((lane >> cutlass.Int32(4)) << cutlass.Int32(3))
            b_c32 = (lane & cutlass.Int32(8)) << cutlass.Int32(1)
            k_base0 = _swizzle_off(b_r16, b_c32, d_warp)
            v_base0 = _swizzle_off(b_r16, b_c32, _BC)

            # Register-resident Q fragment for all D in {32, 64, 128, 256} (max 16 u32 regs/thread)
            qfrag = cute.make_rmem_tensor(cute.make_layout((n_kblk_warp, 4), stride=(4, 1)), cutlass.Uint32)
            q_m_lo = g_base + row
            q_m_hi = q_m_lo + cutlass.Int32(8)
            q_hq_lo = h_kv * gqa_group + q_m_lo
            q_hq_hi = q_hq_lo + cutlass.Int32(8)
            Q_batch_u32 = cutlass.Int64(b) * cutlass.Int64(num_q_heads) * cutlass.Int64(head_dim // 4)
            d_off_u32 = cutlass.Int64(0)
            if cutlass.const_expr(split_d):
                d_off_u32 = cutlass.Int64(warp * cutlass.Int32(d_warp // 4))
            q_lo_off = Q_batch_u32 + cutlass.Int64(q_hq_lo) * cutlass.Int64(head_dim // 4) + d_off_u32
            q_hi_off = Q_batch_u32 + cutlass.Int64(q_hq_hi) * cutlass.Int64(head_dim // 4) + d_off_u32
            for kb in cutlass.range_constexpr(n_kblk_warp):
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

            # Vectorized Q scales [B, H_kv, D/32] and global K channel scales [H_kv, D/32] (1 word/warp for all D!)
            scale_warp_off = cutlass.Int64(0)
            if cutlass.const_expr(split_d):
                scale_warp_off = cutlass.Int64(warp * cutlass.Int32(n_kblk_warp))
            Qs_addr = cutlass.Uint64(Qs_u8.iterator.toint()) + cutlass.Uint64(
                (cutlass.Int64(b) * cutlass.Int64(num_kv_heads) + cutlass.Int64(h_kv)) * cutlass.Int64(n_kblk_total)
                + scale_warp_off
            )
            Ksc_addr = cutlass.Uint64(K_chan_scale_u8.iterator.toint()) + cutlass.Uint64(
                cutlass.Int64(h_kv) * cutlass.Int64(n_kblk_total) + scale_warp_off
            )
            if cutlass.const_expr(d_warp == 32):
                qs_word = _ldg_nc_u8(Qs_addr)
                ks_word = _ldg_nc_u8(Ksc_addr)
            elif cutlass.const_expr(d_warp == 64):
                qs_word = _ldg_nc_u16(Qs_addr)
                ks_word = _ldg_nc_u16(Ksc_addr)
            else:
                qs_word = ldg32_nc(Qs_addr)
                ks_word = ldg32_nc(Ksc_addr)

            # Hoisted K/V pool thread bases, strides, and block_table row pointer
            k_chunks_per_row = d_warp // 16
            k_s_step = 32 // k_chunks_per_row
            k_s0 = lane // cutlass.Int32(k_chunks_per_row)
            k_d0 = (lane & cutlass.Int32(k_chunks_per_row - 1)) << cutlass.Int32(4)
            k_dst_rel = cutlass.Uint32(_swizzle_off(k_s0, k_d0, d_warp))

            v_d0 = lane >> cutlass.Int32(1)
            v_s0 = (lane & cutlass.Int32(1)) << cutlass.Int32(4)
            v_dst_rel = cutlass.Uint32(_swizzle_off(v_d0, v_s0, _BC))

            d_off_warp = cutlass.Int32(0)
            if cutlass.const_expr(split_d):
                d_off_warp = warp * cutlass.Int32(d_warp)

            kv_row_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(head_dim)
            k_page_stride = cutlass.Int64(page_size) * kv_row_stride
            k_tile_stride = cutlass.Int64(_BC) * kv_row_stride
            k_src_step = cutlass.Uint64(cutlass.Int64(k_s_step) * kv_row_stride)
            k_thread_base = cutlass.Uint64(K_pool_u8.iterator.toint()) + cutlass.Uint64(
                cutlass.Int64(h_kv * cutlass.Int32(head_dim) + d_off_warp)
                + cutlass.Int64(k_s0) * kv_row_stride
                + cutlass.Int64(k_d0)
            )

            v_d_stride = cutlass.Int64(num_kv_heads) * cutlass.Int64(page_size)
            v_page_stride = cutlass.Int64(head_dim) * v_d_stride
            v_src_step = cutlass.Uint64(cutlass.Int64(16) * v_d_stride)
            v_thread_base = cutlass.Uint64(V_pool_u8.iterator.toint()) + cutlass.Uint64(
                cutlass.Int64(h_kv) * cutlass.Int64(page_size)
                + cutlass.Int64(d_off_warp + v_d0) * v_d_stride
                + cutlass.Int64(v_s0)
            )
            bt_row_base = cutlass.Uint64(block_table.iterator.toint()) + cutlass.Uint64(
                (cutlass.Int64(b) * cutlass.Int64(max_blocks)) << cutlass.Int64(2)
            )

            s_frag = cute.make_rmem_tensor(cute.make_layout((n_qk_tiles, 4), stride=(4, 1)), cutlass.Float32)
            pv_acc = cute.make_rmem_tensor(cute.make_layout((n_pv_tiles_warp, 4), stride=(4, 1)), cutlass.Float32)
            m_lo = neg_inf
            m_hi = neg_inf
            l_lo = cutlass.Float32(0.0)
            l_hi = cutlass.Float32(0.0)
            for nt in cutlass.range_constexpr(n_pv_tiles_warp):
                pv_acc[nt, 0] = cutlass.Float32(0.0)
                pv_acc[nt, 1] = cutlass.Float32(0.0)
                pv_acc[nt, 2] = cutlass.Float32(0.0)
                pv_acc[nt, 3] = cutlass.Float32(0.0)

            # Incremental division-free page cursor initialized once per warp
            pf_page = cutlass.Int32(0)
            pf_in_tile = cutlass.Int32(0)
            if warp_tiles > cutlass.Int32(0):
                pf_page = my_first_tile // page_bc_ratio
                pf_in_tile = my_first_tile - pf_page * page_bc_ratio

            # 32-bit SMEM stage ring pointers (s_V stage = s_K stage + v_k_delta saves 3 regs)
            k_st_cur = warp_k_base
            k_st_nxt = warp_k_base + stage_stride_u32
            k_st_pf = warp_k_base + stage_stride_u32 + stage_stride_u32

            if cutlass.const_expr(stages == 3):
                if warp_tiles > cutlass.Int32(0):
                    _issue_decode_kv_stage_ptrs(
                        k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, bt_row_base,
                        k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                        pf_page, pf_in_tile, d_warp,
                    )
                    cute.arch.cp_async_commit_group()
                    pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)

                    if cutlass.Int32(1) < warp_tiles:
                        _issue_decode_kv_stage_ptrs(
                            k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                            k_thread_base, v_thread_base, bt_row_base,
                            k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                            pf_page, pf_in_tile, d_warp,
                        )
                        pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_warp()
            else:
                if warp_tiles > cutlass.Int32(0):
                    _issue_decode_kv_stage_ptrs(
                        k_st_cur + k_dst_rel, k_st_cur + v_k_delta + v_dst_rel,
                        k_thread_base, v_thread_base, bt_row_base,
                        k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                        pf_page, pf_in_tile, d_warp,
                    )
                    pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_warp()

            my_it = cutlass.Int32(0)
            kv_tile = my_first_tile
            while my_it < warp_tiles:
                # Prefetch placement:
                # - Split-KV (stages=3): issue pf before QK (warp-private buffers, 0 CTA barriers).
                # - Split-D  (stages=2): issue nxt before QK (barrier at end of prev iter freed nxt).
                # - Split-D  (stages=3): issue pf AFTER the single CTA barrier (guarantees peer done reading pf!).
                if cutlass.const_expr((not split_d) and stages == 3):
                    if my_it + cutlass.Int32(2) < warp_tiles:
                        _issue_decode_kv_stage_ptrs(
                            k_st_pf + k_dst_rel, k_st_pf + v_k_delta + v_dst_rel,
                            k_thread_base, v_thread_base, bt_row_base,
                            k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                            pf_page, pf_in_tile, d_warp,
                        )
                        pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)
                    cute.arch.cp_async_commit_group()
                elif cutlass.const_expr(stages == 2):
                    if my_it + cutlass.Int32(1) < warp_tiles:
                        _issue_decode_kv_stage_ptrs(
                            k_st_nxt + k_dst_rel, k_st_nxt + v_k_delta + v_dst_rel,
                            k_thread_base, v_thread_base, bt_row_base,
                            k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                            pf_page, pf_in_tile, d_warp,
                        )
                        pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)
                    cute.arch.cp_async_commit_group()

                # Cold-only tail V sanitization BEFORE QK MMA (s_frag dead -> zero register pressure impact!)
                if _warp_any_eq(kv_tile, n_kv_tiles_total - cutlass.Int32(1)) != cutlass.Int32(0):
                    _no_ifcvt_fence()
                    valid_kv = seq_len - (kv_tile << cutlass.Int32(5))
                    if valid_kv < cutlass.Int32(_BC):
                        _zero_v_tile_tail_smem_warp(
                            k_st_cur + v_k_delta + v_dst_rel,
                            valid_kv,
                            lane,
                            d_warp,
                        )
                        sync_warp()

                # QK with OUTER-kb, INNER-np ordering (eliminates accumulator RAW hazards)
                for kb in cutlass.range_constexpr(n_kblk_warp):
                    k_off_kb = k_st_cur + cutlass.Uint32(k_base0 ^ cutlass.Int32((kb & 3) << 5))
                    qa0 = qfrag[kb, 0]
                    qa1 = qfrag[kb, 1]
                    qa2 = qfrag[kb, 2]
                    qa3 = qfrag[kb, 3]
                    for np in cutlass.range_constexpr(n_qk_pairs):
                        b00, b01, b10, b11 = ldmatrix_x4(k_off_kb + cutlass.Uint32(np * 16 * d_warp))
                        nt0 = np * 2
                        nt1 = nt0 + 1
                        if cutlass.const_expr(kb == 0):
                            z0 = cutlass.Float32(0.0)
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qs_word, ks_word,
                                0, 0,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                z0, z0, z0, z0,
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qs_word, ks_word,
                                0, 0,
                            )
                        else:
                            s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt0, 0], s_frag[nt0, 1], s_frag[nt0, 2], s_frag[nt0, 3],
                                qa0, qa1, qa2, qa3,
                                b00, b01,
                                qs_word, ks_word,
                                kb & 3, kb & 3,
                            )
                            s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3] = mma_m16n8k32_mxf8_f32(
                                s_frag[nt1, 0], s_frag[nt1, 1], s_frag[nt1, 2], s_frag[nt1, 3],
                                qa0, qa1, qa2, qa3,
                                b10, b11,
                                qs_word, ks_word,
                                kb & 3, kb & 3,
                            )

                # Split-D: exchange partial QK logits S = S_0 + S_1 via dead s_K[cur] (zero extra SMEM, 0 bank conflicts)
                if cutlass.const_expr(split_d):
                    sync_warp()  # Order all lanes QK ldmatrix_x4 reads from s_K[cur] before overwriting s_K[cur] (ITS WAR safety)
                    s_lane_off = cutlass.Uint32(lane << cutlass.Int32(3))
                    my_s_base = k_st_cur + s_lane_off
                    for nt in cutlass.range_constexpr(n_qk_tiles):
                        _sts64_f32(my_s_base + cutlass.Uint32(nt * 512), s_frag[nt, 0], s_frag[nt, 1])
                        _sts64_f32(my_s_base + cutlass.Uint32(nt * 512 + 256), s_frag[nt, 2], s_frag[nt, 3])
                    cute.arch.barrier()

                    if cutlass.const_expr(stages == 3):
                        # Both warps finished prev-iter reads from k_st_pf before this barrier -> safe to prefetch now!
                        if my_it + cutlass.Int32(2) < warp_tiles:
                            _issue_decode_kv_stage_ptrs(
                                k_st_pf + k_dst_rel, k_st_pf + v_k_delta + v_dst_rel,
                                k_thread_base, v_thread_base, bt_row_base,
                                k_page_stride, k_tile_stride, v_page_stride, k_src_step, v_src_step,
                                pf_page, pf_in_tile, d_warp,
                            )
                            pf_page, pf_in_tile = _advance_page_cursor(pf_page, pf_in_tile, page_bc_ratio, kv_step)
                        cute.arch.cp_async_commit_group()

                    peer_s_base = k_st_cur + peer_delta + s_lane_off
                    for nt in cutlass.range_constexpr(n_qk_tiles):
                        ps0, ps1 = _lds64_f32(peer_s_base + cutlass.Uint32(nt * 512))
                        ps2, ps3 = _lds64_f32(peer_s_base + cutlass.Uint32(nt * 512 + 256))
                        s_frag[nt, 0], s_frag[nt, 1] = add_rn_f32x2(s_frag[nt, 0], s_frag[nt, 1], ps0, ps1)
                        s_frag[nt, 2], s_frag[nt, 3] = add_rn_f32x2(s_frag[nt, 2], s_frag[nt, 3], ps2, ps3)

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

                if softmax_scale_log2 == cutlass.Float32(0.0):
                    _no_ifcvt_fence()
                    for nt in cutlass.range_constexpr(n_qk_tiles):
                        for j in cutlass.range_constexpr(4):
                            if s_frag[nt, j] != neg_inf:
                                s_frag[nt, j] = mul_rn_f32(s_frag[nt, j], cutlass.Float32(0.0))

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
                    alpha_lo = ex2_approx_f32((m_lo - new_max_lo) * eff_scale_log2)
                alpha_hi = cutlass.Float32(1.0)
                if m_hi != neg_inf and new_max_hi > m_hi:
                    alpha_hi = ex2_approx_f32((m_hi - new_max_hi) * eff_scale_log2)

                m_lo = new_max_lo
                m_hi = new_max_hi

                if _warp_any_ne_one_pair(alpha_lo, alpha_hi) != cutlass.Int32(0):
                    _no_ifcvt_fence()
                    l_lo = l_lo * alpha_lo
                    l_hi = l_hi * alpha_hi
                    for nt in cutlass.range_constexpr(n_pv_tiles_warp):
                        pv_acc[nt, 0], pv_acc[nt, 1] = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], alpha_lo, alpha_lo)
                        pv_acc[nt, 2], pv_acc[nt, 3] = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], alpha_hi, alpha_hi)

                # Unfolded (s - m) * eff_scale_log2 + 8.0 avoids R2-C1 FP32 cancellation at huge |m| & scale=0 NaNs
                lsum_lo0 = cutlass.Float32(0.0)
                lsum_lo1 = cutlass.Float32(0.0)
                lsum_hi0 = cutlass.Float32(0.0)
                lsum_hi1 = cutlass.Float32(0.0)
                u01_lo, lsum_lo0, lsum_lo1 = _softmax_pair_to_fp8_ord(
                    s_frag[0, 0], s_frag[0, 1], s_frag[1, 0], s_frag[1, 1],
                    m_lo, eff_scale_log2, lsum_lo0, lsum_lo1,
                )
                u01_hi, lsum_hi0, lsum_hi1 = _softmax_pair_to_fp8_ord(
                    s_frag[0, 2], s_frag[0, 3], s_frag[1, 2], s_frag[1, 3],
                    m_hi, eff_scale_log2, lsum_hi0, lsum_hi1,
                )
                u23_lo, lsum_lo0, lsum_lo1 = _softmax_pair_to_fp8_ord(
                    s_frag[2, 0], s_frag[2, 1], s_frag[3, 0], s_frag[3, 1],
                    m_lo, eff_scale_log2, lsum_lo0, lsum_lo1,
                )
                u23_hi, lsum_hi0, lsum_hi1 = _softmax_pair_to_fp8_ord(
                    s_frag[2, 2], s_frag[2, 3], s_frag[3, 2], s_frag[3, 3],
                    m_hi, eff_scale_log2, lsum_hi0, lsum_hi1,
                )

                # PV: zero-SMEM register-direct P + paired ldmatrix.x4 on s_V overlapped with lsum reduction
                a0, a1, a2, a3 = _pack_p_reg_to_a(u01_lo, u01_hi, u23_lo, u23_hi, lane)
                lsum_lo = lsum_lo0 + lsum_lo1
                lsum_hi = lsum_hi0 + lsum_hi1
                v_base_stage = k_st_cur + v_k_delta + cutlass.Uint32(v_base0)
                for np in cutlass.range_constexpr(n_pv_pairs_warp):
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
                    if cutlass.const_expr(split_d):
                        cute.arch.barrier()
                    else:
                        cute.arch.sync_warp()
                    k_tmp = k_st_cur
                    k_st_cur = k_st_nxt
                    k_st_nxt = k_tmp

                my_it = my_it + cutlass.Int32(1)
                kv_tile = kv_tile + cutlass.Int32(kv_step)

            if cutlass.const_expr(stages == 3):
                if warp_tiles > cutlass.Int32(0):
                    cute.arch.cp_async_wait_group(0)

            # CTA-cooperative 2-warp reduction in aliased s_K (ONLY for Split-KV D=32/64/128; Split-D needs none!)
            if cutlass.const_expr(not split_d):
                cute.arch.barrier()
                if warp == cutlass.Int32(1):
                    if tid_g == cutlass.Int32(0):
                        sts_f32(s_K_base + cutlass.Uint32(row << cutlass.Int32(2)), m_lo)
                        sts_f32(s_K_base + cutlass.Uint32((row + cutlass.Int32(8)) << cutlass.Int32(2)), m_hi)
                        sts_f32(s_K_base + cutlass.Uint32(64 + (row << cutlass.Int32(2))), l_lo)
                        sts_f32(s_K_base + cutlass.Uint32(64 + ((row + cutlass.Int32(8)) << cutlass.Int32(2))), l_hi)
                    lane_off = s_K_base + cutlass.Uint32(128) + cutlass.Uint32(lane << cutlass.Int32(2))
                    for nt in cutlass.range_constexpr(n_pv_tiles_warp):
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
                    a0_lo = _merge_alpha_gtu_f32(l_lo, m_lo, m_new_lo, eff_scale_log2)
                    a1_lo = _merge_alpha_gtu_f32(l1_lo, m1_lo, m_new_lo, eff_scale_log2)
                    m_lo = m_new_lo
                    l_lo = l_lo * a0_lo + l1_lo * a1_lo

                    m_new_hi = fmax_f32(m_hi, m1_hi)
                    a0_hi = _merge_alpha_gtu_f32(l_hi, m_hi, m_new_hi, eff_scale_log2)
                    a1_hi = _merge_alpha_gtu_f32(l1_hi, m1_hi, m_new_hi, eff_scale_log2)
                    m_hi = m_new_hi
                    l_hi = l_hi * a0_hi + l1_hi * a1_hi

                    lane_off = s_K_base + cutlass.Uint32(128) + cutlass.Uint32(lane << cutlass.Int32(2))
                    for nt in cutlass.range_constexpr(n_pv_tiles_warp):
                        off = lane_off + cutlass.Uint32(nt * 512)
                        o1_0 = lds_f32(off)
                        o1_1 = lds_f32(off + cutlass.Uint32(128))
                        o1_2 = lds_f32(off + cutlass.Uint32(256))
                        o1_3 = lds_f32(off + cutlass.Uint32(384))
                        pv_acc[nt, 0] = pv_acc[nt, 0] * a0_lo + o1_0 * a1_lo
                        pv_acc[nt, 1] = pv_acc[nt, 1] * a0_lo + o1_1 * a1_lo
                        pv_acc[nt, 2] = pv_acc[nt, 2] * a0_hi + o1_2 * a1_hi
                        pv_acc[nt, 3] = pv_acc[nt, 3] * a0_hi + o1_3 * a1_hi

            # Epilogue: Split-D writes O / O_partial with BOTH warps in parallel; Split-KV writes with warp 0.
            m_row_lo = g_base + row
            m_row_hi = m_row_lo + cutlass.Int32(8)
            h_q_lo = h_kv * gqa_group + m_row_lo
            h_q_hi = h_q_lo + cutlass.Int32(8)
            Vsc_base = cutlass.Int64(h_kv) * cutlass.Int64(head_dim)
            vsc_gmem_base = cutlass.Uint64(V_chan_scale_f32.iterator.toint()) + cutlass.Uint64(Vsc_base << cutlass.Int64(2))

            if active_splits == cutlass.Int32(1):
                do_write = cutlass.Int32(1)
                if cutlass.const_expr(not split_d):
                    if warp != cutlass.Int32(0):
                        do_write = cutlass.Int32(0)
                if do_write != cutlass.Int32(0):
                    inv_l_lo = _inv_l_gtu_f32(cutlass.Float32(1.0), l_lo)
                    inv_l_hi = _inv_l_gtu_f32(cutlass.Float32(1.0), l_hi)

                    o_lo_base = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_lo)) * cutlass.Int64(head_dim)
                    o_hi_base = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_hi)) * cutlass.Int64(head_dim)
                    for nt in cutlass.range_constexpr(n_pv_tiles_warp):
                        n_col = d_off_warp + cutlass.Int32(nt * 8) + (tid_g << cutlass.Int32(1))
                        vs0, vs1 = _ldg64_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(n_col) << cutlass.Int64(2)))
                        if m_row_lo < gqa_group:
                            s0, s1 = mul_rn_f32x2(inv_l_lo, inv_l_lo, vs0, vs1)
                            o0, o1 = mul_rn_f32x2(pv_acc[nt, 0], pv_acc[nt, 1], s0, s1)
                            _st_global_u32(O_u16.iterator + o_lo_base + cutlass.Int64(n_col), f32x2_to_bf16x2(o0, o1))
                        if m_row_hi < gqa_group:
                            s2, s3 = mul_rn_f32x2(inv_l_hi, inv_l_hi, vs0, vs1)
                            o2, o3 = mul_rn_f32x2(pv_acc[nt, 2], pv_acc[nt, 3], s2, s3)
                            _st_global_u32(O_u16.iterator + o_hi_base + cutlass.Int64(n_col), f32x2_to_bf16x2(o2, o3))
            else:
                split_base = cutlass.Int32(0)
                if cutlass.const_expr(use_plan):
                    split_base = work_table[(cutlass.Int64(bidx) << cutlass.Int64(2)) + cutlass.Int64(3)]
                    off_lo = cutlass.Int64(h_q_lo) * cutlass.Int64(partial_stride) + cutlass.Int64(split_base + split_id)
                    off_hi = cutlass.Int64(h_q_hi) * cutlass.Int64(partial_stride) + cutlass.Int64(split_base + split_id)
                else:
                    off_lo = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_lo)) * cutlass.Int64(num_splits) + cutlass.Int64(split_id)
                    off_hi = (cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_hi)) * cutlass.Int64(num_splits) + cutlass.Int64(split_id)
                if warp == cutlass.Int32(0):
                    if m_row_lo < gqa_group and tid_g == cutlass.Int32(0):
                        m_lo_out = m_lo
                        if has_sync == cutlass.Int32(0):
                            m_lo_out = neg_inf
                            if m_lo != neg_inf:
                                m_lo_out = m_lo * softmax_scale_log2
                        M_partial[off_lo] = m_lo_out
                        L_partial[off_lo] = l_lo * cutlass.Float32(_INV_P_SCALE_F32)
                    if m_row_hi < gqa_group and tid_g == cutlass.Int32(0):
                        m_hi_out = m_hi
                        if has_sync == cutlass.Int32(0):
                            m_hi_out = neg_inf
                            if m_hi != neg_inf:
                                m_hi_out = m_hi * softmax_scale_log2
                        M_partial[off_hi] = m_hi_out
                        L_partial[off_hi] = l_hi * cutlass.Float32(_INV_P_SCALE_F32)

                # Vectorized 64-bit st.global.v2.f32 O_partial writes (skip empty splits when fused sync active)
                do_op_write = cutlass.Int32(1)
                if n_kv_tiles == cutlass.Int32(0) and has_sync != cutlass.Int32(0):
                    do_op_write = cutlass.Int32(0)
                if cutlass.const_expr(not split_d):
                    if warp != cutlass.Int32(0):
                        do_op_write = cutlass.Int32(0)
                if do_op_write != cutlass.Int32(0):
                    op_gmem_base = cutlass.Uint64(O_partial.iterator.toint())
                    o_part_lo_addr = op_gmem_base + cutlass.Uint64((off_lo * cutlass.Int64(head_dim)) << cutlass.Int64(2))
                    o_part_hi_addr = op_gmem_base + cutlass.Uint64((off_hi * cutlass.Int64(head_dim)) << cutlass.Int64(2))
                    for nt in cutlass.range_constexpr(n_pv_tiles_warp):
                        n_col_b = cutlass.Uint64(cutlass.Int64(d_off_warp + cutlass.Int32(nt * 8) + (tid_g << cutlass.Int32(1))) << cutlass.Int64(2))
                        if m_row_lo < gqa_group:
                            _stg64_noalloc_f32(o_part_lo_addr + n_col_b, pv_acc[nt, 0], pv_acc[nt, 1])
                        if m_row_hi < gqa_group:
                            _stg64_noalloc_f32(o_part_hi_addr + n_col_b, pv_acc[nt, 2], pv_acc[nt, 3])

                # Fused 2-warp parallel last-CTA atomic reduction across all num_splits splits
                if has_sync != cutlass.Int32(0):
                    # CTA-scope barrier orders warp 1's partial writes before warp 0's atom.acq_rel.gpu
                    # (PTX cumulativity: atom.acq_rel.gpu emits MEMBAR.ALL.GPU release + CCTL.IVALL acquire).
                    cute.arch.barrier()

                    g_end = gqa_group - g_base
                    if g_end > cutlass.Int32(16):
                        g_end = cutlass.Int32(16)

                    # Single atomic_add per work-unit (b, h_kv, q_grp) on lane 0: 8x-16x less L2 atomic contention
                    # than per-head atomics (all g_end heads in this work-unit are produced together by the same CTA).
                    if tidx == cutlass.Int32(0):
                        h_q_base = h_kv * gqa_group + g_base
                        bhq_base = cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q_base)
                        prev = cute.arch.atomic_add(
                            sync_counter.iterator + bhq_base,
                            cutlass.Int32(1),
                            sem="acq_rel",
                            scope="gpu",
                        )
                        sync_target = target_counter
                        if has_sync == cutlass.Int32(2):
                            sync_target = active_splits
                        is_winner = cutlass.Uint32(0)
                        if prev + cutlass.Int32(1) == sync_target:
                            is_winner = cutlass.Uint32(1)
                            if has_sync == cutlass.Int32(2):
                                _stg_noalloc_s32(sync_counter.iterator + bhq_base, cutlass.Int32(0))
                        sts32(s_K_base, is_winner)
                    cute.arch.barrier()
                    is_winner_cta = lds32(s_K_base)

                    if is_winner_cta != cutlass.Uint32(0):
                        eff_scale_red = softmax_scale_log2
                        if softmax_scale_log2 == cutlass.Float32(0.0):
                            eff_scale_red = cutlass.Float32(1.0)
                        mp_gmem_base = cutlass.Uint64(M_partial.iterator.toint())
                        lp_gmem_base = cutlass.Uint64(L_partial.iterator.toint())
                        op_gmem_base = cutlass.Uint64(O_partial.iterator.toint())
                        ou_gmem_base = cutlass.Uint64(O_u16.iterator.toint())

                        # Hoist V_chan_scale_f32 loads ONCE per warp (shared across all Q heads in GQA group)
                        vsc0 = cutlass.Float32(0.0)
                        vsc1 = cutlass.Float32(0.0)
                        vsc2 = cutlass.Float32(0.0)
                        vsc3 = cutlass.Float32(0.0)
                        vsc4 = cutlass.Float32(0.0)
                        vsc5 = cutlass.Float32(0.0)
                        vsc6 = cutlass.Float32(0.0)
                        vsc7 = cutlass.Float32(0.0)
                        if cutlass.const_expr(head_dim == 256):
                            vsc0, vsc1, vsc2, vsc3 = _ldg128_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(4)))
                            vsc4, vsc5, vsc6, vsc7 = _ldg128_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(512) + (cutlass.Int64(lane) << cutlass.Int64(4))))
                        elif cutlass.const_expr(head_dim == 128):
                            vsc0, vsc1, vsc2, vsc3 = _ldg128_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(4)))
                        elif cutlass.const_expr(head_dim == 64):
                            vsc0, vsc1 = _ldg64_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(3)))
                        else:
                            vsc0 = _ldg_nc_f32(vsc_gmem_base + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(2)))

                        # 2 warps reduce even/odd Q heads in parallel
                        g_off = warp
                        while g_off < g_end:
                            h_q = h_kv * gqa_group + g_base + g_off
                            bhq_idx = cutlass.Int64(b) * cutlass.Int64(num_q_heads) + cutlass.Int64(h_q)
                            if cutlass.const_expr(use_plan):
                                off_bhq = cutlass.Int64(h_q) * cutlass.Int64(partial_stride) + cutlass.Int64(split_base)
                            else:
                                off_bhq = bhq_idx * cutlass.Int64(num_splits)
                            m_row_addr = mp_gmem_base + cutlass.Uint64(off_bhq << cutlass.Int64(2))
                            l_row_addr = lp_gmem_base + cutlass.Uint64(off_bhq << cutlass.Int64(2))
                            o_row_part_addr = op_gmem_base + cutlass.Uint64((off_bhq * cutlass.Int64(head_dim)) << cutlass.Int64(2))

                            # Pass 1: 32-lane coalesced M_partial max + overlap first-32 L_partial load (1 round-trip for sp<=32!)
                            red_splits = active_splits
                            mk0 = neg_inf
                            lk0 = cutlass.Float32(0.0)
                            if lane < red_splits:
                                mk0 = _ldg_f32(m_row_addr + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(2)))
                                lk0 = _ldg_f32(l_row_addr + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(2)))
                            m_lane = mk0
                            sk_base = cutlass.Int32(32)
                            while sk_base < red_splits:
                                sk = sk_base + lane
                                if sk < red_splits:
                                    mk = _ldg_f32(m_row_addr + cutlass.Uint64(cutlass.Int64(sk) << cutlass.Int64(2)))
                                    m_lane = fmax_f32(m_lane, mk)
                                sk_base = sk_base + cutlass.Int32(32)
                            sync_warp()
                            m_final = fmax_f32(m_lane, shfl_bfly_f32(m_lane, cutlass.Int32(16)))
                            m_final = fmax_f32(m_final, shfl_bfly_f32(m_final, cutlass.Int32(8)))
                            m_final = fmax_f32(m_final, shfl_bfly_f32(m_final, cutlass.Int32(4)))
                            m_final = fmax_f32(m_final, shfl_bfly_f32(m_final, cutlass.Int32(2)))
                            m_final = fmax_f32(m_final, shfl_bfly_f32(m_final, cutlass.Int32(1)))

                            # Pass 2: Tiled-by-32 cooperative L_partial + unrolled weak LDG.E.NA.128 O_partial reduction
                            l_final = cutlass.Float32(0.0)
                            a0 = cutlass.Float32(0.0)
                            a1 = cutlass.Float32(0.0)
                            a2 = cutlass.Float32(0.0)
                            a3 = cutlass.Float32(0.0)
                            a4 = cutlass.Float32(0.0)
                            a5 = cutlass.Float32(0.0)
                            a6 = cutlass.Float32(0.0)
                            a7 = cutlass.Float32(0.0)

                            sk_base = cutlass.Int32(0)
                            while sk_base < red_splits:
                                sk = sk_base + lane
                                alpha_lane = cutlass.Float32(0.0)
                                contrib_lane = cutlass.Float32(0.0)
                                active_bit = cutlass.Int32(0)
                                if sk < red_splits:
                                    mk = mk0
                                    lk = lk0
                                    if sk_base != cutlass.Int32(0):
                                        mk = _ldg_f32(m_row_addr + cutlass.Uint64(cutlass.Int64(sk) << cutlass.Int64(2)))
                                        lk = _ldg_f32(l_row_addr + cutlass.Uint64(cutlass.Int64(sk) << cutlass.Int64(2)))
                                    if lk > cutlass.Float32(0.0):
                                        alpha_lane = ex2_approx_f32((mk - m_final) * eff_scale_red)
                                        contrib_lane = alpha_lane * lk
                                        active_bit = cutlass.Int32(1)
                                    elif lk != lk:
                                        contrib_lane = lk
                                sync_warp()
                                lc = contrib_lane + shfl_bfly_f32(contrib_lane, cutlass.Int32(16))
                                lc = lc + shfl_bfly_f32(lc, cutlass.Int32(8))
                                lc = lc + shfl_bfly_f32(lc, cutlass.Int32(4))
                                lc = lc + shfl_bfly_f32(lc, cutlass.Int32(2))
                                lc = lc + shfl_bfly_f32(lc, cutlass.Int32(1))
                                l_final = l_final + lc

                                active_mask = _warp_ballot_nz(active_bit)
                                if active_mask != cutlass.Uint32(0):
                                    if cutlass.const_expr(head_dim == 256):
                                        lane_off16 = cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(4))
                                        chunk_base_addr = o_row_part_addr + cutlass.Uint64(cutlass.Int64(sk_base) * cutlass.Int64(1024)) + lane_off16
                                        # 4-way batched weak LDG.E.NA.128 (8x 128b in flight/warp = 8 KiB/CTA!)
                                        while _popc_u32(active_mask) >= cutlass.Int32(4):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i1 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i2 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i3 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))

                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            al1 = _shfl_idx_f32_sync(alpha_lane, i1)
                                            al2 = _shfl_idx_f32_sync(alpha_lane, i2)
                                            al3 = _shfl_idx_f32_sync(alpha_lane, i3)

                                            p0_a = chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(10))
                                            p1_a = chunk_base_addr + cutlass.Uint64(cutlass.Int64(i1) << cutlass.Int64(10))
                                            p2_a = chunk_base_addr + cutlass.Uint64(cutlass.Int64(i2) << cutlass.Int64(10))
                                            p3_a = chunk_base_addr + cutlass.Uint64(cutlass.Int64(i3) << cutlass.Int64(10))

                                            x0, x1, x2, x3 = _ldg128_noalloc_f32(p0_a)
                                            x4, x5, x6, x7 = _ldg128_noalloc_f32(p0_a + cutlass.Uint64(512))
                                            y0, y1, y2, y3 = _ldg128_noalloc_f32(p1_a)
                                            y4, y5, y6, y7 = _ldg128_noalloc_f32(p1_a + cutlass.Uint64(512))
                                            z0, z1, z2, z3 = _ldg128_noalloc_f32(p2_a)
                                            z4, z5, z6, z7 = _ldg128_noalloc_f32(p2_a + cutlass.Uint64(512))
                                            w0, w1, w2, w3 = _ldg128_noalloc_f32(p3_a)
                                            w4, w5, w6, w7 = _ldg128_noalloc_f32(p3_a + cutlass.Uint64(512))

                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                            a2, a3 = fma_rn_f32x2(x2, x3, al0, al0, a2, a3)
                                            a4, a5 = fma_rn_f32x2(x4, x5, al0, al0, a4, a5)
                                            a6, a7 = fma_rn_f32x2(x6, x7, al0, al0, a6, a7)

                                            a0, a1 = fma_rn_f32x2(y0, y1, al1, al1, a0, a1)
                                            a2, a3 = fma_rn_f32x2(y2, y3, al1, al1, a2, a3)
                                            a4, a5 = fma_rn_f32x2(y4, y5, al1, al1, a4, a5)
                                            a6, a7 = fma_rn_f32x2(y6, y7, al1, al1, a6, a7)

                                            a0, a1 = fma_rn_f32x2(z0, z1, al2, al2, a0, a1)
                                            a2, a3 = fma_rn_f32x2(z2, z3, al2, al2, a2, a3)
                                            a4, a5 = fma_rn_f32x2(z4, z5, al2, al2, a4, a5)
                                            a6, a7 = fma_rn_f32x2(z6, z7, al2, al2, a6, a7)

                                            a0, a1 = fma_rn_f32x2(w0, w1, al3, al3, a0, a1)
                                            a2, a3 = fma_rn_f32x2(w2, w3, al3, al3, a2, a3)
                                            a4, a5 = fma_rn_f32x2(w4, w5, al3, al3, a4, a5)
                                            a6, a7 = fma_rn_f32x2(w6, w7, al3, al3, a6, a7)

                                        while active_mask != cutlass.Uint32(0):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            p0_a = chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(10))
                                            x0, x1, x2, x3 = _ldg128_noalloc_f32(p0_a)
                                            x4, x5, x6, x7 = _ldg128_noalloc_f32(p0_a + cutlass.Uint64(512))
                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                            a2, a3 = fma_rn_f32x2(x2, x3, al0, al0, a2, a3)
                                            a4, a5 = fma_rn_f32x2(x4, x5, al0, al0, a4, a5)
                                            a6, a7 = fma_rn_f32x2(x6, x7, al0, al0, a6, a7)
                                    elif cutlass.const_expr(head_dim == 128):
                                        lane_off16 = cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(4))
                                        chunk_base_addr = o_row_part_addr + cutlass.Uint64(cutlass.Int64(sk_base) * cutlass.Int64(512)) + lane_off16
                                        while _popc_u32(active_mask) >= cutlass.Int32(4):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i1 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i2 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i3 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))

                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            al1 = _shfl_idx_f32_sync(alpha_lane, i1)
                                            al2 = _shfl_idx_f32_sync(alpha_lane, i2)
                                            al3 = _shfl_idx_f32_sync(alpha_lane, i3)

                                            x0, x1, x2, x3 = _ldg128_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(9)))
                                            y0, y1, y2, y3 = _ldg128_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i1) << cutlass.Int64(9)))
                                            z0, z1, z2, z3 = _ldg128_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i2) << cutlass.Int64(9)))
                                            w0, w1, w2, w3 = _ldg128_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i3) << cutlass.Int64(9)))

                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                            a2, a3 = fma_rn_f32x2(x2, x3, al0, al0, a2, a3)
                                            a0, a1 = fma_rn_f32x2(y0, y1, al1, al1, a0, a1)
                                            a2, a3 = fma_rn_f32x2(y2, y3, al1, al1, a2, a3)
                                            a0, a1 = fma_rn_f32x2(z0, z1, al2, al2, a0, a1)
                                            a2, a3 = fma_rn_f32x2(z2, z3, al2, al2, a2, a3)
                                            a0, a1 = fma_rn_f32x2(w0, w1, al3, al3, a0, a1)
                                            a2, a3 = fma_rn_f32x2(w2, w3, al3, al3, a2, a3)

                                        while active_mask != cutlass.Uint32(0):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            x0, x1, x2, x3 = _ldg128_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(9)))
                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                            a2, a3 = fma_rn_f32x2(x2, x3, al0, al0, a2, a3)
                                    elif cutlass.const_expr(head_dim == 64):
                                        lane_off8 = cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(3))
                                        chunk_base_addr = o_row_part_addr + cutlass.Uint64(cutlass.Int64(sk_base) * cutlass.Int64(256)) + lane_off8
                                        while _popc_u32(active_mask) >= cutlass.Int32(2):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i1 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            al1 = _shfl_idx_f32_sync(alpha_lane, i1)
                                            x0, x1 = _ldg64_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(8)))
                                            y0, y1 = _ldg64_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i1) << cutlass.Int64(8)))
                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                            a0, a1 = fma_rn_f32x2(y0, y1, al1, al1, a0, a1)
                                        while active_mask != cutlass.Uint32(0):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            x0, x1 = _ldg64_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(8)))
                                            a0, a1 = fma_rn_f32x2(x0, x1, al0, al0, a0, a1)
                                    else:
                                        lane_off4 = cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(2))
                                        chunk_base_addr = o_row_part_addr + cutlass.Uint64(cutlass.Int64(sk_base) * cutlass.Int64(128)) + lane_off4
                                        while _popc_u32(active_mask) >= cutlass.Int32(2):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            i1 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            al1 = _shfl_idx_f32_sync(alpha_lane, i1)
                                            x0 = _ldg_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(7)))
                                            y0 = _ldg_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i1) << cutlass.Int64(7)))
                                            a0 = a0 + al0 * x0 + al1 * y0
                                        while active_mask != cutlass.Uint32(0):
                                            i0 = _ctz_u32(active_mask)
                                            active_mask = active_mask & (active_mask - cutlass.Uint32(1))
                                            al0 = _shfl_idx_f32_sync(alpha_lane, i0)
                                            x0 = _ldg_noalloc_f32(chunk_base_addr + cutlass.Uint64(cutlass.Int64(i0) << cutlass.Int64(7)))
                                            a0 = a0 + al0 * x0

                                sk_base = sk_base + cutlass.Int32(32)

                            inv_l = _inv_l_gtu_f32(cutlass.Float32(_INV_P_SCALE_F32), l_final)

                            o_out_addr = ou_gmem_base + cutlass.Uint64((bhq_idx * cutlass.Int64(head_dim)) << cutlass.Int64(1))
                            if cutlass.const_expr(head_dim == 256):
                                f0, f1 = mul_rn_f32x2(inv_l, inv_l, vsc0, vsc1)
                                f2, f3 = mul_rn_f32x2(inv_l, inv_l, vsc2, vsc3)
                                f4, f5 = mul_rn_f32x2(inv_l, inv_l, vsc4, vsc5)
                                f6, f7 = mul_rn_f32x2(inv_l, inv_l, vsc6, vsc7)
                                r0, r1 = mul_rn_f32x2(a0, a1, f0, f1)
                                r2, r3 = mul_rn_f32x2(a2, a3, f2, f3)
                                r4, r5 = mul_rn_f32x2(a4, a5, f4, f5)
                                r6, r7 = mul_rn_f32x2(a6, a7, f6, f7)
                                stg64_u32(
                                    o_out_addr + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(3)),
                                    f32x2_to_bf16x2(r0, r1),
                                    f32x2_to_bf16x2(r2, r3),
                                )
                                stg64_u32(
                                    o_out_addr + cutlass.Uint64(cutlass.Int64(256) + (cutlass.Int64(lane) << cutlass.Int64(3))),
                                    f32x2_to_bf16x2(r4, r5),
                                    f32x2_to_bf16x2(r6, r7),
                                )
                            elif cutlass.const_expr(head_dim == 128):
                                f0, f1 = mul_rn_f32x2(inv_l, inv_l, vsc0, vsc1)
                                f2, f3 = mul_rn_f32x2(inv_l, inv_l, vsc2, vsc3)
                                r0, r1 = mul_rn_f32x2(a0, a1, f0, f1)
                                r2, r3 = mul_rn_f32x2(a2, a3, f2, f3)
                                stg64_u32(
                                    o_out_addr + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(3)),
                                    f32x2_to_bf16x2(r0, r1),
                                    f32x2_to_bf16x2(r2, r3),
                                )
                            elif cutlass.const_expr(head_dim == 64):
                                f0, f1 = mul_rn_f32x2(inv_l, inv_l, vsc0, vsc1)
                                r0, r1 = mul_rn_f32x2(a0, a1, f0, f1)
                                _st_global_u32_addr(
                                    o_out_addr + cutlass.Uint64(cutlass.Int64(lane) << cutlass.Int64(2)),
                                    f32x2_to_bf16x2(r0, r1),
                                )
                            else:
                                O_u16[bhq_idx * cutlass.Int64(32) + cutlass.Int64(lane)] = f32_to_bf16_u16(a0 * (inv_l * vsc0))

                            g_off = g_off + cutlass.Int32(2)

    cute.arch.barrier()
    if pdl != cutlass.Int32(0):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()


_MAX_1D_ELEMS = 1 << 40


@dsl_user_op
def _gmem_1d(ptr_i64: cutlass.Int64, dtype, align_bytes: int, *, loc=None, ip=None) -> cute.Tensor:
    t = cute.make_tensor(
        cute.make_ptr(dtype, ptr_i64, cute.AddressSpace.gmem, assumed_align=align_bytes, loc=loc, ip=ip),
        cute.make_layout((_MAX_1D_ELEMS,), loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    return type(t)(t, dtype=dtype, loc=loc, ip=ip)


@cute.jit
def mxfp8_decode_paged_d32_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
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
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            32, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            32, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_d64_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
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
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            64, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            64, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_d128_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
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
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            128, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=6,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            128, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=6,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_d256_sm120(
    q_ptr: cutlass.Int64,
    qs_ptr: cutlass.Int64,
    k_ptr: cutlass.Int64,
    ks_ptr: cutlass.Int64,
    v_ptr: cutlass.Int64,
    vs_ptr: cutlass.Int64,
    bt_ptr: cutlass.Int64,
    sl_ptr: cutlass.Int64,
    o_ptr: cutlass.Int64,
    mp_ptr: cutlass.Int64,
    lp_ptr: cutlass.Int64,
    op_ptr: cutlass.Int64,
    sc_ptr: cutlass.Int64,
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
    if pdl != cutlass.Int32(0):
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            256, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=4,
            preferred_smem_carveout=100,
        )
    else:
        _mxfp8_decode_paged_kernel(
            _gmem_1d(q_ptr, cutlass.Uint32, 16),
            _gmem_1d(qs_ptr, cutlass.Uint8, 1),
            _gmem_1d(k_ptr, cutlass.Uint8, 16),
            _gmem_1d(ks_ptr, cutlass.Uint8, 1),
            _gmem_1d(v_ptr, cutlass.Uint8, 16),
            _gmem_1d(vs_ptr, cutlass.Float32, 4),
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            _gmem_1d(o_ptr, cutlass.Uint16, 16),
            _gmem_1d(mp_ptr, cutlass.Float32, 4),
            _gmem_1d(lp_ptr, cutlass.Float32, 4),
            _gmem_1d(op_ptr, cutlass.Float32, 4),
            _gmem_1d(sc_ptr, cutlass.Int32, 4),
            batch, num_q_heads, num_kv_heads, max_blocks, num_splits, target_counter,
            has_sync, page_size, softmax_scale_log2, pdl,
            _gmem_1d(bt_ptr, cutlass.Int32, 4),
            _gmem_1d(sl_ptr, cutlass.Int32, 4),
            num_splits,
            256, 2, 3, False,
        ).launch(
            grid=[grid_x, num_splits, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=4,
            preferred_smem_carveout=100,
        )
