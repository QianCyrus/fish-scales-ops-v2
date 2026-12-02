"""SM120 MXFP8 attention raw ops (Phase 5 AOT kernels)."""
from __future__ import annotations


def mxfp8_attn_fwd(q_fp8, q_scales, k_fp8, k_scales, v_fp8, v_scales, softmax_scale, causal):
    raise NotImplementedError("mxfp8_attn_fwd AOT kernel is scheduled for Phase 5")


def mxfp8_attn_fwd_paged(
    q_fp8, q_scales, k_pool, k_chan_scale, v_pool, v_chan_scale,
    qo_indptr, paged_kv_indices, paged_kv_indptr, paged_kv_last_page_len,
    work_units, total_work, causal, softmax_scale,
):
    raise NotImplementedError("mxfp8_attn_fwd_paged AOT kernel is scheduled for Phase 5")


def mxfp8_decode_paged(
    q_fp8, q_scales, k_pool, k_chan_scale, v_pool, v_chan_scale,
    block_table, seq_lens, m_partial, l_partial, o_partial, sync_counter,
    num_splits, target_counter, softmax_scale,
):
    raise NotImplementedError("mxfp8_decode_paged AOT kernel is scheduled for Phase 5")
