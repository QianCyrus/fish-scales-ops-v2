"""SM120 dynamic makespan split planner and dyn_d32..d256 decode entrypoints."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from .attn_decode_ptx import (
    _BC,
    _shfl_bfly_i32,
    _stg128_u32,
)
from .attn_decode_core import _gmem_1d, _mxfp8_decode_paged_kernel

@cute.kernel
def _mxfp8_decode_plan_splits_kernel(
    seq_lens: cute.Tensor,
    work_table: cute.Tensor,
    plan_header: cute.Tensor,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    head_dim: cutlass.Int32,
    num_sms: cutlass.Int32,
    max_ctas: cutlass.Int32,
    partial_stride: cutlass.Int32,
    force_unsplit: cutlass.Int32,
):
    """Single-CTA GPU dynamic Split-K planner for SM120 MXFP8 paged decode.

    Reads live `seq_lens[0..batch-1]` directly on device (zero CPU-GPU sync, 100% CUDA Graph safe),
    minimizes global RTX 5090 makespan across candidate KV-tile chunk sizes, and writes:
      - plan_header[0..3] = [total_ctas, partial_stride, best_chunk, total_split_slots]
      - work_table[cta, 0..3] (packed 16B descriptor):
          w0 = b | (h_kv << 16) | (q_grp << 24)
          w1 = kv_tile_start | (kv_tile_end << 16)
          w2 = split_id | (req_num_splits << 16)
          w3 = split_base (request partial offset in [0, partial_stride))
    Split CTAs are emitted first [0, P_ctas), unsplit CTAs second [P_ctas, total_ctas).
    """
    tidx, _, _ = cute.arch.thread_idx()
    warp = tidx >> cutlass.Int32(5)
    lane = tidx & cutlass.Int32(31)

    smem = cutlass.utils.SmemAllocator()
    s_nb = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4096,)), byte_alignment=16)
    s_sb = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4096,)), byte_alignment=16)
    s_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4096,)), byte_alignment=16)
    s_cand_cost = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), byte_alignment=16)
    s_cand_c = smem.allocate_tensor(cutlass.Int32, cute.make_layout((64,)), byte_alignment=16)
    s_red_sum = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
    s_red_max = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)
    s_meta = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), byte_alignment=16)

    gqa_group = num_q_heads // num_kv_heads
    q_groups = (gqa_group + cutlass.Int32(15)) >> cutlass.Int32(4)
    h_wu = num_kv_heads * q_groups
    g_end = gqa_group
    if g_end > cutlass.Int32(16):
        g_end = cutlass.Int32(16)

    wt_base = cutlass.Uint64(work_table.iterator.toint())
    min_ctas = batch * h_wu

    # Fast path: cannot split, forced unsplit, or batch > 4096 (already >> num_sms)
    do_fast_unsplit = cutlass.Int32(0)
    if (
        batch <= cutlass.Int32(0)
        or batch > cutlass.Int32(4096)
        or force_unsplit != cutlass.Int32(0)
        or min_ctas >= max_ctas
        or partial_stride < cutlass.Int32(2)
    ):
        do_fast_unsplit = cutlass.Int32(1)

    if do_fast_unsplit != cutlass.Int32(0):
        total_ctas = min_ctas
        if total_ctas > max_ctas:
            total_ctas = max_ctas
        idx = tidx
        while idx < total_ctas:
            b = idx // h_wu
            wu = idx - b * h_wu
            h_kv = wu // q_groups
            q_grp = wu - h_kv * q_groups
            sl = seq_lens[b]
            nb = cutlass.Int32(0)
            if sl > cutlass.Int32(0):
                nb = (sl + cutlass.Int32(_BC - 1)) >> cutlass.Int32(5)
            w0 = cutlass.Uint32(b) | (cutlass.Uint32(h_kv) << cutlass.Uint32(16)) | (cutlass.Uint32(q_grp) << cutlass.Uint32(24))
            w1 = cutlass.Uint32(nb) << cutlass.Uint32(16)
            w2 = cutlass.Uint32(1) << cutlass.Uint32(16)
            w3 = cutlass.Uint32(0)
            _stg128_u32(wt_base + cutlass.Uint64(cutlass.Int64(idx) << cutlass.Int64(4)), w0, w1, w2, w3)
            idx = idx + cutlass.Int32(256)
        if tidx == cutlass.Int32(0):
            plan_header[cutlass.Int32(0)] = total_ctas
            plan_header[cutlass.Int32(1)] = partial_stride
            plan_header[cutlass.Int32(2)] = cutlass.Int32(-1)
            plan_header[cutlass.Int32(3)] = cutlass.Int32(0)
    else:
        # Phase 1: Load seq_lens -> s_nb, compute sum_n and max_n
        l_sum = cutlass.Int32(0)
        l_max = cutlass.Int32(0)
        b_i = tidx
        while b_i < batch:
            sl = seq_lens[b_i]
            nb = cutlass.Int32(0)
            if sl > cutlass.Int32(0):
                nb = (sl + cutlass.Int32(_BC - 1)) >> cutlass.Int32(5)
            s_nb[b_i] = nb
            l_sum = l_sum + nb
            if nb > l_max:
                l_max = nb
            b_i = b_i + cutlass.Int32(256)

        l_sum = l_sum + _shfl_bfly_i32(l_sum, cutlass.Int32(16))
        l_sum = l_sum + _shfl_bfly_i32(l_sum, cutlass.Int32(8))
        l_sum = l_sum + _shfl_bfly_i32(l_sum, cutlass.Int32(4))
        l_sum = l_sum + _shfl_bfly_i32(l_sum, cutlass.Int32(2))
        l_sum = l_sum + _shfl_bfly_i32(l_sum, cutlass.Int32(1))

        m_peer = _shfl_bfly_i32(l_max, cutlass.Int32(16))
        if m_peer > l_max:
            l_max = m_peer
        m_peer = _shfl_bfly_i32(l_max, cutlass.Int32(8))
        if m_peer > l_max:
            l_max = m_peer
        m_peer = _shfl_bfly_i32(l_max, cutlass.Int32(4))
        if m_peer > l_max:
            l_max = m_peer
        m_peer = _shfl_bfly_i32(l_max, cutlass.Int32(2))
        if m_peer > l_max:
            l_max = m_peer
        m_peer = _shfl_bfly_i32(l_max, cutlass.Int32(1))
        if m_peer > l_max:
            l_max = m_peer

        if lane == cutlass.Int32(0):
            s_red_sum[warp] = l_sum
            s_red_max[warp] = l_max
        cute.arch.barrier()

        if tidx == cutlass.Int32(0):
            tot_n = cutlass.Int32(0)
            mx_n = cutlass.Int32(0)
            for wi in cutlass.range(0, 8, 1, unroll=1):
                tot_n = tot_n + s_red_sum[wi]
                wm = s_red_max[wi]
                if wm > mx_n:
                    mx_n = wm
            s_meta[cutlass.Int32(0)] = tot_n
            s_meta[cutlass.Int32(1)] = mx_n
            s_meta[cutlass.Int32(2)] = cutlass.Int32(0x7FFFFFFF)
        cute.arch.barrier()

        sum_n = s_meta[cutlass.Int32(0)]
        max_n = s_meta[cutlass.Int32(1)]

        # Phase 2: Parallel 48-candidate makespan evaluation (threads 0..47)
        s_per_req_cap = cutlass.Int32(64)
        if head_dim >= cutlass.Int32(128):
            s_per_req_cap = cutlass.Int32(32)

        if max_n > cutlass.Int32(4):
            if tidx < cutlass.Int32(48):
                c_val = cutlass.Int32(0x7FFFFFFF)
                if tidx > cutlass.Int32(0):
                    c_val = cutlass.Int32(4)
                    step = cutlass.Int32(1)
                    while step < tidx:
                        nxt = c_val + (c_val >> cutlass.Int32(2))
                        if nxt <= c_val:
                            nxt = c_val + cutlass.Int32(1)
                        c_val = nxt
                        step = step + cutlass.Int32(1)

                cost = cutlass.Float32(1e30)
                valid_c = cutlass.Int32(1)
                if tidx > cutlass.Int32(0) and c_val >= max_n:
                    valid_c = cutlass.Int32(0)

                if valid_c != cutlass.Int32(0):
                    alpha_cta = cutlass.Float32(1.5)
                    alpha_sync = cutlass.Float32(4.5)
                    beta_red = cutlass.Float32(0.10) * cutlass.Float32(g_end)
                    g_bw = cutlass.Float32(0.75) * cutlass.Float32(num_sms)
                    if g_bw < cutlass.Float32(16.0):
                        g_bw = cutlass.Float32(16.0)

                    tot_s = cutlass.Int32(0)
                    tot_active_s = cutlass.Int32(0)
                    tot_split_slots = cutlass.Int32(0)
                    max_req_t = cutlass.Float32(0.0)
                    max_red_t = cutlass.Float32(0.0)

                    bi = cutlass.Int32(0)
                    while bi < batch:
                        nb = s_nb[bi]
                        if nb == cutlass.Int32(0):
                            tot_s = tot_s + cutlass.Int32(1)
                        else:
                            sb = cutlass.Int32(1)
                            if nb > c_val:
                                sb = (nb + c_val - cutlass.Int32(1)) // c_val
                                if sb > s_per_req_cap:
                                    sb = s_per_req_cap
                            tot_s = tot_s + sb
                            tot_active_s = tot_active_s + sb
                            w = (nb + sb - cutlass.Int32(1)) // sb
                            t_b = cutlass.Float32(w)
                            if sb > cutlass.Int32(1):
                                tot_split_slots = tot_split_slots + sb
                                red = alpha_sync + beta_red * cutlass.Float32(sb)
                                if red > max_red_t:
                                    max_red_t = red
                                t_b = t_b + red
                            if t_b > max_req_t:
                                max_req_t = t_b
                        bi = bi + cutlass.Int32(1)

                    if tot_s * h_wu <= max_ctas and tot_split_slots <= partial_stride:
                        n_act = h_wu * tot_active_s
                        t_bw = (
                            cutlass.Float32(h_wu * sum_n) + alpha_cta * cutlass.Float32(n_act)
                        ) / g_bw + max_red_t
                        base_cost = max_req_t
                        if t_bw > base_cost:
                            base_cost = t_bw
                        waves = (n_act + num_sms - cutlass.Int32(1)) // num_sms
                        if waves > cutlass.Int32(1):
                            base_cost = base_cost + cutlass.Float32(0.5) * cutlass.Float32(waves - cutlass.Int32(1))
                        cost = base_cost

                s_cand_cost[tidx] = cost
                s_cand_c[tidx] = c_val
            cute.arch.barrier()

            if tidx == cutlass.Int32(0):
                best_cost = cutlass.Float32(1e30)
                best_c = cutlass.Int32(0x7FFFFFFF)
                ci = cutlass.Int32(0)
                while ci < cutlass.Int32(48):
                    cc = s_cand_cost[ci]
                    cv = s_cand_c[ci]
                    if cc < best_cost - cutlass.Float32(1e-4) or (
                        cc <= best_cost + cutlass.Float32(1e-4) and cv > best_c
                    ):
                        best_cost = cc
                        best_c = cv
                    ci = ci + cutlass.Int32(1)
                s_meta[cutlass.Int32(2)] = best_c
            cute.arch.barrier()

        best_c = s_meta[cutlass.Int32(2)]

        # Phase 3: Compute per-request s_b and exclusive offsets (split_off vs unsplit_off)
        b_i = tidx
        while b_i < batch:
            nb = s_nb[b_i]
            sb = cutlass.Int32(1)
            if nb > best_c:
                sb = (nb + best_c - cutlass.Int32(1)) // best_c
                if sb > s_per_req_cap:
                    sb = s_per_req_cap
            s_sb[b_i] = sb
            b_i = b_i + cutlass.Int32(256)
        cute.arch.barrier()

        if tidx == cutlass.Int32(0):
            run_spl = cutlass.Int32(0)
            run_uns = cutlass.Int32(0)
            bi = cutlass.Int32(0)
            while bi < batch:
                sb = s_sb[bi]
                if sb > cutlass.Int32(1):
                    s_off[bi] = run_spl
                    run_spl = run_spl + sb
                else:
                    s_off[bi] = run_uns
                    run_uns = run_uns + cutlass.Int32(1)
                bi = bi + cutlass.Int32(1)
            s_meta[cutlass.Int32(3)] = run_spl
            s_meta[cutlass.Int32(4)] = run_uns
            total_ctas_out = (run_spl + run_uns) * h_wu
            plan_header[cutlass.Int32(0)] = total_ctas_out
            plan_header[cutlass.Int32(1)] = partial_stride
            hdr_c = best_c
            if hdr_c == cutlass.Int32(0x7FFFFFFF):
                hdr_c = cutlass.Int32(-1)
            plan_header[cutlass.Int32(2)] = hdr_c
            plan_header[cutlass.Int32(3)] = run_spl
        cute.arch.barrier()

        total_split_slots = s_meta[cutlass.Int32(3)]

        # Phase 4: Warp-parallel coalesced 16B descriptor emission (split CTAs first, unsplit CTAs second)
        b_w = warp
        while b_w < batch:
            nb = s_nb[b_w]
            sb = s_sb[b_w]
            off_b = s_off[b_w]
            if sb > cutlass.Int32(1):
                q_t = nb // sb
                r_t = nb - q_t * sb
                n_rows = sb * h_wu
                base_row = off_b * h_wu
                idx = lane
                while idx < n_rows:
                    sp = idx // h_wu
                    wu = idx - sp * h_wu
                    h_kv = wu // q_groups
                    q_grp = wu - h_kv * q_groups
                    k_len = q_t
                    k_st = r_t * (q_t + cutlass.Int32(1)) + (sp - r_t) * q_t
                    if sp < r_t:
                        k_len = q_t + cutlass.Int32(1)
                        k_st = sp * k_len
                    k_en = k_st + k_len
                    w0 = cutlass.Uint32(b_w) | (cutlass.Uint32(h_kv) << cutlass.Uint32(16)) | (cutlass.Uint32(q_grp) << cutlass.Uint32(24))
                    w1 = cutlass.Uint32(k_st) | (cutlass.Uint32(k_en) << cutlass.Uint32(16))
                    w2 = cutlass.Uint32(sp) | (cutlass.Uint32(sb) << cutlass.Uint32(16))
                    w3 = cutlass.Uint32(off_b)
                    row = base_row + idx
                    _stg128_u32(wt_base + cutlass.Uint64(cutlass.Int64(row) << cutlass.Int64(4)), w0, w1, w2, w3)
                    idx = idx + cutlass.Int32(32)
            else:
                base_row = (total_split_slots + off_b) * h_wu
                idx = lane
                while idx < h_wu:
                    h_kv = idx // q_groups
                    q_grp = idx - h_kv * q_groups
                    w0 = cutlass.Uint32(b_w) | (cutlass.Uint32(h_kv) << cutlass.Uint32(16)) | (cutlass.Uint32(q_grp) << cutlass.Uint32(24))
                    w1 = cutlass.Uint32(nb) << cutlass.Uint32(16)
                    w2 = cutlass.Uint32(1) << cutlass.Uint32(16)
                    w3 = cutlass.Uint32(0)
                    row = base_row + idx
                    _stg128_u32(wt_base + cutlass.Uint64(cutlass.Int64(row) << cutlass.Int64(4)), w0, w1, w2, w3)
                    idx = idx + cutlass.Int32(32)
            b_w = b_w + cutlass.Int32(8)


@cute.jit
def mxfp8_decode_plan_splits_sm120(
    sl_ptr: cutlass.Int64,
    wt_ptr: cutlass.Int64,
    hdr_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    head_dim: cutlass.Int32,
    num_sms: cutlass.Int32,
    max_ctas: cutlass.Int32,
    partial_stride: cutlass.Int32,
    force_unsplit: cutlass.Int32,
    stream: cuda.CUstream,
):
    _mxfp8_decode_plan_splits_kernel(
        _gmem_1d(sl_ptr, cutlass.Int32, 4),
        _gmem_1d(wt_ptr, cutlass.Int32, 16),
        _gmem_1d(hdr_ptr, cutlass.Int32, 16),
        batch,
        num_q_heads,
        num_kv_heads,
        head_dim,
        num_sms,
        max_ctas,
        partial_stride,
        force_unsplit,
    ).launch(
        grid=[1, 1, 1],
        block=[256, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=False,
        preferred_smem_carveout=100,
    )


@cute.jit
def mxfp8_decode_paged_dyn_d32_sm120(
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
    wt_ptr: cutlass.Int64,
    hdr_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    partial_stride: cutlass.Int32,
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
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            32, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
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
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            32, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_dyn_d64_sm120(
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
    wt_ptr: cutlass.Int64,
    hdr_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    partial_stride: cutlass.Int32,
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
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            64, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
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
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            64, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=8,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_dyn_d128_sm120(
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
    wt_ptr: cutlass.Int64,
    hdr_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    partial_stride: cutlass.Int32,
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
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            128, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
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
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            128, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=6,
            preferred_smem_carveout=100,
        )


@cute.jit
def mxfp8_decode_paged_dyn_d256_sm120(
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
    wt_ptr: cutlass.Int64,
    hdr_ptr: cutlass.Int64,
    batch: cutlass.Int32,
    num_q_heads: cutlass.Int32,
    num_kv_heads: cutlass.Int32,
    max_blocks: cutlass.Int32,
    partial_stride: cutlass.Int32,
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
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            256, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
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
            batch, num_q_heads, num_kv_heads, max_blocks,
            cutlass.Int32(1), cutlass.Int32(1), cutlass.Int32(2),
            page_size, softmax_scale_log2, pdl,
            _gmem_1d(wt_ptr, cutlass.Int32, 16),
            _gmem_1d(hdr_ptr, cutlass.Int32, 16),
            partial_stride,
            256, 2, 3, True,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[64, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            use_pdl=False,
            min_blocks_per_mp=4,
            preferred_smem_carveout=100,
        )
