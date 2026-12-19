"""SM120 unified standalone P2P AllReduce and fused MoE Combine + P2P kernels."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from kernels.common.epilogue import ldg128_nc, stg128_u32
from kernels.common.sync import pdl_launch_dependents_fence, pdl_wait_fence
from .comm_p2p_primitives import (
    _BLOCK_THREADS,
    _HALF_THREADS,
    _NUM_WARPS,
    _apply_post_bias_bf16x8,
    _bar_sync_named,
    _combine_row_vec,
    _ld_global_cg_v4_u32,
    _ld_global_u32,
    _p2p_signal_peer_full,
    _p2p_signal_peer_producers,
    _poll_flag_single_thread,
    _rank_ordered_reduce_bf16x8,
    _rmsnorm_row_consumer_4w,
    _rmsnorm_store_single_pass,
    _st_global_cs_v4_u32,
    _st_global_u32,
)

# 2 & 3. Unified Standalone P2P All-Reduce / Reduce-Scatter (+ Optional RMSNorm)
# =============================================================================

@cute.kernel
def _p2p_allreduce_core_kernel(
    x_i64: cute.Tensor,
    out_i64: cute.Tensor,
    res_in_i64: cute.Tensor,
    norm_w_i64: cute.Tensor,
    res_out_i64: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    norm_eps: cutlass.Float32,
    norm_weight_offset: cutlass.Float32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    HAS_RMSNORM: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    if pdl != cutlass.Int32(0):
        pdl_wait_fence()
    if pdl == cutlass.Int32(2):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()

    smem = cutlass.utils.SmemAllocator()
    s_warp = smem.allocate_tensor(cutlass.Float32, cute.make_layout((_NUM_WARPS,)), byte_alignment=16)
    s_inv_rms = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)), byte_alignment=16)

    active_rows = M
    my_row_base = cutlass.Int32(0)
    peer_row_base = cutlass.Int32(0)
    if reduce_mode != cutlass.Int32(0):
        active_rows = M >> cutlass.Int32(1)
        my_row_base = rank * active_rows
        peer_row_base = (cutlass.Int32(1) - rank) * active_rows

    h_vec = H >> cutlass.Int32(3)
    row_bytes = cutlass.Uint64(H) << cutlass.Uint64(1)
    stage_row_bytes = cutlass.Uint64(slot_hidden) << cutlass.Uint64(1)
    slot_bytes = cutlass.Uint64(stage_rows) * stage_row_bytes
    cta_stage_off = cutlass.Uint64(bidx * slot_rows_per_cta) * stage_row_bytes

    x_base = cutlass.Uint64(x_i64.iterator.toint())
    out_base = cutlass.Uint64(out_i64.iterator.toint())
    flag_off = cutlass.Uint64(bidx) * cutlass.Uint64(flag_stride)
    local_flag_addr = cutlass.Uint64(local_flags_i64) + flag_off
    peer_flag_addr = cutlass.Uint64(peer_flags_i64) + flag_off
    epoch_addr = cutlass.Uint64(local_epochs_i64) + (cutlass.Uint64(bidx) << cutlass.Uint64(2))
    max_spin = cutlass.Uint64(max_spin_i64)
    slot_mask_u = cutlass.Uint32(slot_mask)

    ep = _ld_global_u32(epoch_addr)

    fast_path = cutlass.Int32(0)
    if active_rows <= gdim:
        if h_vec <= cutlass.Int32(_BLOCK_THREADS):
            if active_rows <= stage_rows:
                fast_path = cutlass.Int32(1)

    if fast_path != cutlass.Int32(0):
        ep = ep + cutlass.Uint32(1)
        slot_off = cutlass.Uint64(ep & slot_mask_u) * slot_bytes
        r = bidx
        col_off = cutlass.Uint64(tidx) << cutlass.Uint64(4)
        stage_row_off = cta_stage_off
        out_row_off = cutlass.Uint64(r) * row_bytes

        p0 = cutlass.Uint32(0)
        p1 = cutlass.Uint32(0)
        p2 = cutlass.Uint32(0)
        p3 = cutlass.Uint32(0)
        if tidx < h_vec:
            src_r = peer_row_base + r
            p0, p1, p2, p3 = ldg128_nc(x_base + cutlass.Uint64(src_r) * row_bytes + col_off)
            _st_global_cs_v4_u32(cutlass.Uint64(peer_buf_i64) + slot_off + stage_row_off + col_off, p0, p1, p2, p3)

        _p2p_signal_peer_full(peer_flag_addr, ep, tidx, sync_mode)

        if reduce_mode != cutlass.Int32(0):
            if tidx < h_vec:
                my_r = my_row_base + r
                p0, p1, p2, p3 = ldg128_nc(x_base + cutlass.Uint64(my_r) * row_bytes + col_off)

        if tidx == cutlass.Int32(0):
            _poll_flag_single_thread(local_flag_addr, ep, max_spin)
            _st_global_u32(epoch_addr, ep)
            if pdl == cutlass.Int32(1):
                pdl_launch_dependents_fence()
        cute.arch.barrier()

        o0 = cutlass.Uint32(0)
        o1 = cutlass.Uint32(0)
        o2 = cutlass.Uint32(0)
        o3 = cutlass.Uint32(0)
        if tidx < h_vec:
            q0, q1, q2, q3 = _ld_global_cg_v4_u32(cutlass.Uint64(local_buf_i64) + slot_off + stage_row_off + col_off)
            o0, o1, o2, o3 = _rank_ordered_reduce_bf16x8(p0, p1, p2, p3, q0, q1, q2, q3, rank)

        if cutlass.const_expr(HAS_RMSNORM == 0):
            if tidx < h_vec:
                stg128_u32(out_base + out_row_off + col_off, o0, o1, o2, o3)
        else:
            _rmsnorm_store_single_pass(
                o0, o1, o2, o3,
                res_in_i64, norm_w_i64, out_i64, res_out_i64,
                s_warp, s_inv_rms, r, tidx, h_vec, H, row_bytes, norm_eps, norm_weight_offset,
            )
    else:
        # ---------------------------------------------------------------------
        # Warp-Specialized Producer (Warps 0..3) / Consumer (Warps 4..7) Stream
        # Contiguous per-CTA row slices (zero integer divisions -> STACK=0)!
        # ---------------------------------------------------------------------
        cta_row_base = bidx * slot_rows_per_cta
        prev_start = cutlass.Int32(0)
        prev_rows = cutlass.Int32(0)
        prev_ep = ep
        cur_start = cutlass.Int32(0)
        has_prev = cutlass.Int32(0)

        keep_going = cutlass.Int32(1)
        while keep_going != cutlass.Int32(0):
            has_cur = cutlass.Int32(0)
            cur_rows = cutlass.Int32(0)
            if cur_start < active_rows:
                has_cur = cutlass.Int32(1)
                cur_rows = active_rows - cur_start
                if cur_rows > stage_rows:
                    cur_rows = stage_rows
                ep = ep + cutlass.Uint32(1)
            cur_ep = ep

            if tidx < cutlass.Int32(_HALF_THREADS):
                # PRODUCER WARPS 0..3: push chunk continuously over PCIe Gen 5
                if has_cur != cutlass.Int32(0):
                    n_r = cur_rows - cta_row_base
                    if n_r < cutlass.Int32(0):
                        n_r = cutlass.Int32(0)
                    if n_r > slot_rows_per_cta:
                        n_r = slot_rows_per_cta
                    cur_peer_slot = (
                        cutlass.Uint64(peer_buf_i64)
                        + cutlass.Uint64(
                            (cur_ep & slot_mask_u) * cutlass.Uint32(stage_rows) + cutlass.Uint32(cta_row_base)
                        )
                        * (cutlass.Uint64(slot_hidden) << cutlass.Uint64(1))
                    )
                    k = cutlass.Int32(0)
                    while k < n_r:
                        src_r = peer_row_base + cur_start + cta_row_base + k
                        src_row_addr = x_base + cutlass.Uint64(src_r) * row_bytes
                        dst_row_addr = cur_peer_slot + cutlass.Uint64(k) * row_bytes
                        c = tidx
                        while c < h_vec:
                            col_off = cutlass.Uint64(c) << cutlass.Uint64(4)
                            p0, p1, p2, p3 = ldg128_nc(src_row_addr + col_off)
                            _st_global_cs_v4_u32(dst_row_addr + col_off, p0, p1, p2, p3)
                            c = c + cutlass.Int32(_HALF_THREADS)
                        k = k + cutlass.Int32(1)
                    _p2p_signal_peer_producers(peer_flag_addr, cur_ep, tidx, sync_mode)
            else:
                # CONSUMER WARPS 4..7: simultaneously wait & reduce previous chunk
                ctid = tidx - cutlass.Int32(_HALF_THREADS)
                if has_prev != cutlass.Int32(0):
                    if ctid == cutlass.Int32(0):
                        _poll_flag_single_thread(local_flag_addr, prev_ep, max_spin)
                        if has_cur == cutlass.Int32(0):
                            _st_global_u32(epoch_addr, ep)
                            if pdl == cutlass.Int32(1):
                                pdl_launch_dependents_fence()
                    _bar_sync_named(2, _HALF_THREADS)

                    n_pr = prev_rows - cta_row_base
                    if n_pr < cutlass.Int32(0):
                        n_pr = cutlass.Int32(0)
                    if n_pr > slot_rows_per_cta:
                        n_pr = slot_rows_per_cta
                    prev_local_slot = (
                        cutlass.Uint64(local_buf_i64)
                        + cutlass.Uint64(
                            (prev_ep & slot_mask_u) * cutlass.Uint32(stage_rows) + cutlass.Uint32(cta_row_base)
                        )
                        * (cutlass.Uint64(slot_hidden) << cutlass.Uint64(1))
                    )
                    k2 = cutlass.Int32(0)
                    while k2 < n_pr:
                        out_r = prev_start + cta_row_base + k2
                        my_r = my_row_base + out_r
                        recv_row_addr = prev_local_slot + cutlass.Uint64(k2) * row_bytes
                        if cutlass.const_expr(HAS_RMSNORM == 0):
                            src_row_addr = x_base + cutlass.Uint64(my_r) * row_bytes
                            out_row_addr = out_base + cutlass.Uint64(out_r) * row_bytes
                            c2 = ctid
                            while c2 < h_vec:
                                col_off = cutlass.Uint64(c2) << cutlass.Uint64(4)
                                p0, p1, p2, p3 = ldg128_nc(src_row_addr + col_off)
                                q0, q1, q2, q3 = _ld_global_cg_v4_u32(recv_row_addr + col_off)
                                o0, o1, o2, o3 = _rank_ordered_reduce_bf16x8(p0, p1, p2, p3, q0, q1, q2, q3, rank)
                                stg128_u32(out_row_addr + col_off, o0, o1, o2, o3)
                                c2 = c2 + cutlass.Int32(_HALF_THREADS)
                        else:
                            _rmsnorm_row_consumer_4w(
                                x_base, my_r, recv_row_addr,
                                x_base, s_warp,
                                res_in_i64, norm_w_i64, out_i64, res_out_i64,
                                s_warp, s_inv_rms, out_r, ctid, h_vec, H, row_bytes,
                                rank, cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0),
                                norm_eps, norm_weight_offset,
                            )
                        k2 = k2 + cutlass.Int32(1)

            if has_cur != cutlass.Int32(0):
                cute.arch.barrier()
                prev_start = cur_start
                prev_rows = cur_rows
                prev_ep = cur_ep
                has_prev = cutlass.Int32(1)
                cur_start = cur_start + stage_rows
            else:
                keep_going = cutlass.Int32(0)


@cute.jit
def p2p_allreduce_sm120(
    x_i64: cute.Tensor,
    out_i64: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _p2p_allreduce_core_kernel(
            x_i64, out_i64, out_i64, out_i64, out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, H, slot_hidden, stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            cutlass.Float32(1e-6), cutlass.Float32(0.0),
            pdl, sync_mode, max_spin_i64,
            0,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _p2p_allreduce_core_kernel(
            x_i64, out_i64, out_i64, out_i64, out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, H, slot_hidden, stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            cutlass.Float32(1e-6), cutlass.Float32(0.0),
            pdl, sync_mode, max_spin_i64,
            0,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def p2p_allreduce_rmsnorm_sm120(
    x_i64: cute.Tensor,
    res_in_i64: cute.Tensor,
    norm_w_i64: cute.Tensor,
    norm_out_i64: cute.Tensor,
    res_out_i64: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    norm_eps: cutlass.Float32,
    norm_weight_offset: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _p2p_allreduce_core_kernel(
            x_i64, norm_out_i64, res_in_i64, norm_w_i64, res_out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, H, slot_hidden, stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            norm_eps, norm_weight_offset,
            pdl, sync_mode, max_spin_i64,
            1,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _p2p_allreduce_core_kernel(
            x_i64, norm_out_i64, res_in_i64, norm_w_i64, res_out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, H, slot_hidden, stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            norm_eps, norm_weight_offset,
            pdl, sync_mode, max_spin_i64,
            1,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


# =============================================================================
# 4 & 5. Unified Fused MoE Combine + P2P All-Reduce / Reduce-Scatter (+ RMSNorm)
# =============================================================================

@cute.kernel
def _moe_combine_p2p_core_kernel(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    res_in_i64: cute.Tensor,
    norm_w_i64: cute.Tensor,
    res_out_i64: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    bias_after_reduce: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    norm_eps: cutlass.Float32,
    norm_weight_offset: cutlass.Float32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    HAS_RMSNORM: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()

    if pdl != cutlass.Int32(0):
        pdl_wait_fence()
    if pdl == cutlass.Int32(2):
        if tidx == cutlass.Int32(0):
            pdl_launch_dependents_fence()

    smem = cutlass.utils.SmemAllocator()
    s_warp = smem.allocate_tensor(cutlass.Float32, cute.make_layout((_NUM_WARPS,)), byte_alignment=16)
    s_inv_rms = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)), byte_alignment=16)

    active_rows = M
    my_row_base = cutlass.Int32(0)
    peer_row_base = cutlass.Int32(0)
    if reduce_mode != cutlass.Int32(0):
        active_rows = M >> cutlass.Int32(1)
        my_row_base = rank * active_rows
        peer_row_base = (cutlass.Int32(1) - rank) * active_rows

    has_pre_bias = cutlass.Int32(0)
    has_post_bias = cutlass.Int32(0)
    if has_bias != cutlass.Int32(0):
        if bias_after_reduce == cutlass.Int32(0):
            has_pre_bias = cutlass.Int32(1)
        else:
            has_post_bias = cutlass.Int32(1)

    h_vec = H >> cutlass.Int32(3)
    row_bytes = cutlass.Uint64(H) << cutlass.Uint64(1)
    slot_mask_u = cutlass.Uint32(slot_mask)

    ep = _ld_global_u32(cutlass.Uint64(local_epochs_i64) + (cutlass.Uint64(bidx) << cutlass.Uint64(2)))

    fast_path = cutlass.Int32(0)
    if active_rows <= gdim:
        if h_vec <= cutlass.Int32(_BLOCK_THREADS):
            if active_rows <= stage_rows:
                fast_path = cutlass.Int32(1)

    if fast_path != cutlass.Int32(0):
        ep = ep + cutlass.Uint32(1)
        r = bidx
        col_off = cutlass.Uint64(tidx) << cutlass.Uint64(4)
        stage_off = (
            cutlass.Uint64((ep & slot_mask_u) * cutlass.Uint32(stage_rows) + cutlass.Uint32(bidx * slot_rows_per_cta))
            * (cutlass.Uint64(slot_hidden) << cutlass.Uint64(1))
        )
        out_row_off = cutlass.Uint64(r) * row_bytes

        p0 = cutlass.Uint32(0)
        p1 = cutlass.Uint32(0)
        p2 = cutlass.Uint32(0)
        p3 = cutlass.Uint32(0)
        if tidx < h_vec:
            src_r = peer_row_base + r
            p0, p1, p2, p3 = _combine_row_vec(
                cutlass.Uint64(dn_i64.iterator.toint()), slot_of_flat, topk_w,
                cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                src_r, col_off, row_bytes, topk, has_pre_bias, has_bias_scale, 0,
            )
            _st_global_cs_v4_u32(cutlass.Uint64(peer_buf_i64) + stage_off + col_off, p0, p1, p2, p3)

        _p2p_signal_peer_full(
            cutlass.Uint64(peer_flags_i64) + cutlass.Uint64(bidx) * cutlass.Uint64(flag_stride),
            ep, tidx, sync_mode,
        )

        # In reduce_scatter mode, overlap our own row's combine with PCIe wire flight time!
        if reduce_mode != cutlass.Int32(0):
            if tidx < h_vec:
                my_r = my_row_base + r
                p0, p1, p2, p3 = _combine_row_vec(
                    cutlass.Uint64(dn_i64.iterator.toint()), slot_of_flat, topk_w,
                    cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                    my_r, col_off, row_bytes, topk, has_pre_bias, has_bias_scale, 0,
                )

        if tidx == cutlass.Int32(0):
            _poll_flag_single_thread(
                cutlass.Uint64(local_flags_i64) + cutlass.Uint64(bidx) * cutlass.Uint64(flag_stride),
                ep, cutlass.Uint64(max_spin_i64),
            )
            _st_global_u32(cutlass.Uint64(local_epochs_i64) + (cutlass.Uint64(bidx) << cutlass.Uint64(2)), ep)
            if pdl == cutlass.Int32(1):
                pdl_launch_dependents_fence()
        cute.arch.barrier()

        o0 = cutlass.Uint32(0)
        o1 = cutlass.Uint32(0)
        o2 = cutlass.Uint32(0)
        o3 = cutlass.Uint32(0)
        if tidx < h_vec:
            q0, q1, q2, q3 = _ld_global_cg_v4_u32(cutlass.Uint64(local_buf_i64) + stage_off + col_off)
            o0, o1, o2, o3 = _rank_ordered_reduce_bf16x8(p0, p1, p2, p3, q0, q1, q2, q3, rank)
            o0, o1, o2, o3 = _apply_post_bias_bf16x8(
                o0, o1, o2, o3, cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                r, col_off, row_bytes, has_post_bias, has_bias_scale,
            )

        if cutlass.const_expr(HAS_RMSNORM == 0):
            if tidx < h_vec:
                stg128_u32(cutlass.Uint64(out_i64.iterator.toint()) + out_row_off + col_off, o0, o1, o2, o3)
        else:
            _rmsnorm_store_single_pass(
                o0, o1, o2, o3,
                res_in_i64, norm_w_i64, out_i64, res_out_i64,
                s_warp, s_inv_rms, r, tidx, h_vec, H, row_bytes, norm_eps, norm_weight_offset,
            )
    else:
        # ---------------------------------------------------------------------
        # Warp-Specialized Producer (Warps 0..3) / Consumer (Warps 4..7) Stream
        # Contiguous per-CTA row slices (zero integer divisions -> STACK=0)!
        # ---------------------------------------------------------------------
        save_local = cutlass.Int32(0)
        if reduce_mode == cutlass.Int32(0):
            save_local = cutlass.Int32(1)

        cta_row_base = bidx * slot_rows_per_cta
        prev_start = cutlass.Int32(0)
        prev_rows = cutlass.Int32(0)
        prev_ep = ep
        cur_start = cutlass.Int32(0)
        has_prev = cutlass.Int32(0)

        keep_going = cutlass.Int32(1)
        while keep_going != cutlass.Int32(0):
            has_cur = cutlass.Int32(0)
            cur_rows = cutlass.Int32(0)
            if cur_start < active_rows:
                has_cur = cutlass.Int32(1)
                cur_rows = active_rows - cur_start
                if cur_rows > stage_rows:
                    cur_rows = stage_rows
                ep = ep + cutlass.Uint32(1)
            cur_ep = ep

            if tidx < cutlass.Int32(_HALF_THREADS):
                if has_cur != cutlass.Int32(0):
                    n_r = cur_rows - cta_row_base
                    if n_r < cutlass.Int32(0):
                        n_r = cutlass.Int32(0)
                    if n_r > slot_rows_per_cta:
                        n_r = slot_rows_per_cta
                    cur_peer_slot = (
                        cutlass.Uint64(peer_buf_i64)
                        + cutlass.Uint64(
                            (cur_ep & slot_mask_u) * cutlass.Uint32(stage_rows) + cutlass.Uint32(cta_row_base)
                        )
                        * (cutlass.Uint64(slot_hidden) << cutlass.Uint64(1))
                    )
                    k = cutlass.Int32(0)
                    while k < n_r:
                        out_r = cur_start + cta_row_base + k
                        src_r = peer_row_base + out_r
                        dst_peer_row = cur_peer_slot + cutlass.Uint64(k) * row_bytes
                        dst_save_row = cutlass.Uint64(out_i64.iterator.toint()) + cutlass.Uint64(out_r) * row_bytes
                        c = tidx
                        while c < h_vec:
                            col_off = cutlass.Uint64(c) << cutlass.Uint64(4)
                            p0, p1, p2, p3 = _combine_row_vec(
                                cutlass.Uint64(dn_i64.iterator.toint()), slot_of_flat, topk_w,
                                cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                                src_r, col_off, row_bytes, topk, has_pre_bias, has_bias_scale, 1,
                            )
                            _st_global_cs_v4_u32(dst_peer_row + col_off, p0, p1, p2, p3)
                            if save_local != cutlass.Int32(0):
                                stg128_u32(dst_save_row + col_off, p0, p1, p2, p3)
                            c = c + cutlass.Int32(_HALF_THREADS)
                        k = k + cutlass.Int32(1)
                    _p2p_signal_peer_producers(
                        cutlass.Uint64(peer_flags_i64) + cutlass.Uint64(bidx) * cutlass.Uint64(flag_stride),
                        cur_ep, tidx, sync_mode,
                    )
            else:
                ctid = tidx - cutlass.Int32(_HALF_THREADS)
                if has_prev != cutlass.Int32(0):
                    if ctid == cutlass.Int32(0):
                        _poll_flag_single_thread(
                            cutlass.Uint64(local_flags_i64) + cutlass.Uint64(bidx) * cutlass.Uint64(flag_stride),
                            prev_ep, cutlass.Uint64(max_spin_i64),
                        )
                        if has_cur == cutlass.Int32(0):
                            _st_global_u32(
                                cutlass.Uint64(local_epochs_i64) + (cutlass.Uint64(bidx) << cutlass.Uint64(2)), ep,
                            )
                            if pdl == cutlass.Int32(1):
                                pdl_launch_dependents_fence()
                    _bar_sync_named(2, _HALF_THREADS)

                    n_pr = prev_rows - cta_row_base
                    if n_pr < cutlass.Int32(0):
                        n_pr = cutlass.Int32(0)
                    if n_pr > slot_rows_per_cta:
                        n_pr = slot_rows_per_cta
                    prev_local_slot = (
                        cutlass.Uint64(local_buf_i64)
                        + cutlass.Uint64(
                            (prev_ep & slot_mask_u) * cutlass.Uint32(stage_rows) + cutlass.Uint32(cta_row_base)
                        )
                        * (cutlass.Uint64(slot_hidden) << cutlass.Uint64(1))
                    )
                    k2 = cutlass.Int32(0)
                    while k2 < n_pr:
                        out_r = prev_start + cta_row_base + k2
                        my_r = my_row_base + out_r
                        recv_row_addr = prev_local_slot + cutlass.Uint64(k2) * row_bytes
                        out_row_addr = cutlass.Uint64(out_i64.iterator.toint()) + cutlass.Uint64(out_r) * row_bytes
                        if reduce_mode != cutlass.Int32(0):
                            c_rs = ctid
                            while c_rs < h_vec:
                                col_off = cutlass.Uint64(c_rs) << cutlass.Uint64(4)
                                p0, p1, p2, p3 = _combine_row_vec(
                                    cutlass.Uint64(dn_i64.iterator.toint()), slot_of_flat, topk_w,
                                    cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                                    my_r, col_off, row_bytes, topk, has_pre_bias, has_bias_scale, 1,
                                )
                                stg128_u32(out_row_addr + col_off, p0, p1, p2, p3)
                                c_rs = c_rs + cutlass.Int32(_HALF_THREADS)
                        if cutlass.const_expr(HAS_RMSNORM == 0):
                            c2 = ctid
                            while c2 < h_vec:
                                col_off = cutlass.Uint64(c2) << cutlass.Uint64(4)
                                p0, p1, p2, p3 = _ld_global_cg_v4_u32(out_row_addr + col_off)
                                q0, q1, q2, q3 = _ld_global_cg_v4_u32(recv_row_addr + col_off)
                                o0, o1, o2, o3 = _rank_ordered_reduce_bf16x8(p0, p1, p2, p3, q0, q1, q2, q3, rank)
                                o0, o1, o2, o3 = _apply_post_bias_bf16x8(
                                    o0, o1, o2, o3, cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                                    out_r, col_off, row_bytes, has_post_bias, has_bias_scale,
                                )
                                stg128_u32(out_row_addr + col_off, o0, o1, o2, o3)
                                c2 = c2 + cutlass.Int32(_HALF_THREADS)
                        else:
                            if reduce_mode != cutlass.Int32(0):
                                _bar_sync_named(2, _HALF_THREADS)
                            _rmsnorm_row_consumer_4w(
                                cutlass.Uint64(out_i64.iterator.toint()), out_r, recv_row_addr,
                                cutlass.Uint64(bias_i64.iterator.toint()), bias_scale,
                                res_in_i64, norm_w_i64, out_i64, res_out_i64,
                                s_warp, s_inv_rms, out_r, ctid, h_vec, H, row_bytes,
                                rank, cutlass.Int32(1), has_post_bias, has_bias_scale,
                                norm_eps, norm_weight_offset,
                            )
                        k2 = k2 + cutlass.Int32(1)

            if has_cur != cutlass.Int32(0):
                cute.arch.barrier()
                prev_start = cur_start
                prev_rows = cur_rows
                prev_ep = cur_ep
                has_prev = cutlass.Int32(1)
                cur_start = cur_start + stage_rows
            else:
                keep_going = cutlass.Int32(0)


@cute.jit
def moe_combine_p2p_sm120(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    out_i64: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    bias_after_reduce: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_combine_p2p_core_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            out_i64, out_i64, out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, topk, H, slot_hidden, has_bias, has_bias_scale, bias_after_reduce,
            stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            cutlass.Float32(1e-6), cutlass.Float32(0.0),
            pdl, sync_mode, max_spin_i64,
            0,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_combine_p2p_core_kernel(
            dn_i64, slot_of_flat, topk_w, out_i64, bias_i64, bias_scale,
            out_i64, out_i64, out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, topk, H, slot_hidden, has_bias, has_bias_scale, bias_after_reduce,
            stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            cutlass.Float32(1e-6), cutlass.Float32(0.0),
            pdl, sync_mode, max_spin_i64,
            0,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )


@cute.jit
def moe_combine_p2p_rmsnorm_sm120(
    dn_i64: cute.Tensor,
    slot_of_flat: cute.Tensor,
    topk_w: cute.Tensor,
    bias_i64: cute.Tensor,
    bias_scale: cute.Tensor,
    res_in_i64: cute.Tensor,
    norm_w_i64: cute.Tensor,
    norm_out_i64: cute.Tensor,
    res_out_i64: cute.Tensor,
    local_buf_i64: cutlass.Int64,
    peer_buf_i64: cutlass.Int64,
    local_flags_i64: cutlass.Int64,
    peer_flags_i64: cutlass.Int64,
    local_epochs_i64: cutlass.Int64,
    M: cutlass.Int32,
    topk: cutlass.Int32,
    H: cutlass.Int32,
    slot_hidden: cutlass.Int32,
    has_bias: cutlass.Int32,
    has_bias_scale: cutlass.Int32,
    bias_after_reduce: cutlass.Int32,
    stage_rows: cutlass.Int32,
    slot_rows_per_cta: cutlass.Int32,
    slot_mask: cutlass.Int32,
    flag_stride: cutlass.Int32,
    rank: cutlass.Int32,
    reduce_mode: cutlass.Int32,
    norm_eps: cutlass.Float32,
    norm_weight_offset: cutlass.Float32,
    grid_x: cutlass.Int32,
    pdl: cutlass.Int32,
    sync_mode: cutlass.Int32,
    max_spin_i64: cutlass.Int64,
    stream: cuda.CUstream,
):
    if pdl != cutlass.Int32(0):
        _moe_combine_p2p_core_kernel(
            dn_i64, slot_of_flat, topk_w, norm_out_i64, bias_i64, bias_scale,
            res_in_i64, norm_w_i64, res_out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, topk, H, slot_hidden, has_bias, has_bias_scale, bias_after_reduce,
            stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            norm_eps, norm_weight_offset,
            pdl, sync_mode, max_spin_i64,
            1,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )
    else:
        _moe_combine_p2p_core_kernel(
            dn_i64, slot_of_flat, topk_w, norm_out_i64, bias_i64, bias_scale,
            res_in_i64, norm_w_i64, res_out_i64,
            local_buf_i64, peer_buf_i64, local_flags_i64, peer_flags_i64, local_epochs_i64,
            M, topk, H, slot_hidden, has_bias, has_bias_scale, bias_after_reduce,
            stage_rows, slot_rows_per_cta, slot_mask, flag_stride, rank, reduce_mode,
            norm_eps, norm_weight_offset,
            pdl, sync_mode, max_spin_i64,
            1,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[_BLOCK_THREADS, 1, 1],
            stream=stream,
            use_pdl=False,
        )
