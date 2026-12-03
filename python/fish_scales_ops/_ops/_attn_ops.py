"""Phase 5: SM120 MXFP8 attention raw ops backed by AOT CuTe-DSL TVM-FFI kernels."""
from __future__ import annotations

import torch

from .._core.config import get_config
from .._core.device_ctx import device_guard, get_device_ctx
from .._core.loader import get_kernel, get_tuning_table

_LOG2E = 1.4426950408889634
_BC_BY_D = {32: 128, 64: 64, 128: 64, 256: 32}
_SUPPORTED_D = (32, 64, 128, 256)

_KERNEL_CACHE: dict[str, object] = {}
# dev_idx -> (sm_major, sm_count, prefill_tile_order, pdl)
_ATTN_CTX_CACHE: dict[int, tuple[int, int, int, int]] = {}


def _cached_kernel(name: str):
    fn = _KERNEL_CACHE.get(name)
    if fn is None:
        fn = get_kernel(name)
        _KERNEL_CACHE[name] = fn
    return fn


def _attn_fast_ctx(device: torch.device, op_name: str) -> tuple[int, int, int]:
    """Cached per-device (sm_count, prefill_tile_order, pdl) — zero CUDA API calls in capture."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _ATTN_CTX_CACHE.get(idx)
    if cached is not None:
        if cached[0] < 12:
            raise RuntimeError(f"{op_name} launch failed: operation not supported")
        return cached[1], cached[2], cached[3]
    ctx = get_device_ctx(device)
    if ctx.sm_major < 12:
        _ATTN_CTX_CACHE[idx] = (ctx.sm_major, max(1, ctx.sm_count), 0, 0)
        raise RuntimeError(f"{op_name} launch failed: operation not supported")
    attn_cfg = get_tuning_table()["families"]["attention"]
    tile_order = int(attn_cfg.get("prefill_tile_order", 0))
    pdl = 1 if (get_config().pdl_enabled and int(attn_cfg.get("pdl_enabled", 1)) != 0) else 0
    sm_count = max(1, ctx.sm_count)
    _ATTN_CTX_CACHE[idx] = (ctx.sm_major, sm_count, tile_order, pdl)
    return sm_count, tile_order, pdl


def _contig(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def mxfp8_attn_fwd(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scales: torch.Tensor,
    v_fp8: torch.Tensor,
    v_scales: torch.Tensor,
    softmax_scale: float,
    causal: bool,
) -> torch.Tensor:
    if not (q_fp8.is_cuda and k_fp8.is_cuda and v_fp8.is_cuda):
        raise RuntimeError("q/k/v must be CUDA tensors")
    if not (q_scales.is_cuda and k_scales.is_cuda and v_scales.is_cuda):
        raise RuntimeError("q/k/v scales must be CUDA tensors")
    dev = q_fp8.device
    if not (
        k_fp8.device == dev
        and v_fp8.device == dev
        and q_scales.device == dev
        and k_scales.device == dev
        and v_scales.device == dev
    ):
        raise RuntimeError(f"mxfp8_attn_fwd: all tensors must be on {dev}")
    if not (
        q_fp8.dtype == torch.float8_e4m3fn
        and k_fp8.dtype == torch.float8_e4m3fn
        and v_fp8.dtype == torch.float8_e4m3fn
    ):
        raise RuntimeError("q_fp8 / k_fp8 / v_fp8 must be float8_e4m3fn")
    if not (
        q_scales.dtype == torch.uint8
        and k_scales.dtype == torch.uint8
        and v_scales.dtype == torch.uint8
    ):
        raise RuntimeError("q/k/v scales must be uint8 (UE8M0)")
    if not (q_fp8.dim() == 4 and k_fp8.dim() == 4 and v_fp8.dim() == 4):
        raise RuntimeError("q/k/v must be 4D")

    B = int(q_fp8.size(0))
    Sq = int(q_fp8.size(1))
    H_q = int(q_fp8.size(2))
    D = int(q_fp8.size(3))
    Sk = int(k_fp8.size(1))
    H_kv = int(k_fp8.size(2))
    if k_fp8.size(0) != B or k_fp8.size(3) != D:
        raise RuntimeError("K shape mismatch: expected [B,Sk,H_kv,D]")
    if v_fp8.size(0) != B or v_fp8.size(1) != D or v_fp8.size(2) != H_kv or v_fp8.size(3) != Sk:
        raise RuntimeError("V must be pre-transposed [B,D,H_kv,Sk]")
    if H_kv <= 0 or H_q % H_kv != 0:
        raise RuntimeError("H_q must be a multiple of H_kv (GQA)")

    sm_count, tile_order, pdl = _attn_fast_ctx(q_fp8.device, "mxfp8_attn_fwd")
    if D not in _BC_BY_D:
        raise RuntimeError(f"mxfp8_attn_fwd launch failed: unsupported head_dim={D}")
    bc = _BC_BY_D[D]
    if Sq % 64 != 0 or Sk % bc != 0:
        raise RuntimeError(f"mxfp8_attn_fwd launch failed: invalid Sq={Sq} or Sk={Sk} for D={D} (Br=64, Bc={bc})")

    o = torch.empty((B, Sq, H_q, D), dtype=torch.bfloat16, device=q_fp8.device)
    total_work = B * H_q * (Sq // 64)
    if total_work == 0:
        return o

    q_c = _contig(q_fp8)
    if (q_c.data_ptr() & 15) != 0:
        q_c = q_c.clone()
    qs_c = _contig(q_scales)
    if (qs_c.data_ptr() & 3) != 0:
        qs_c = qs_c.clone()
    k_c = _contig(k_fp8)
    if (k_c.data_ptr() & 15) != 0:
        k_c = k_c.clone()
    ks_c = _contig(k_scales)
    if (ks_c.data_ptr() & 3) != 0:
        ks_c = ks_c.clone()
    v_c = _contig(v_fp8)
    if (v_c.data_ptr() & 15) != 0:
        v_c = v_c.clone()
    vs_c = _contig(v_scales)
    if (vs_c.data_ptr() & 3) != 0:
        vs_c = vs_c.clone()

    grid_x = total_work

    fn = _cached_kernel(f"mxfp8_attn_fwd_d{D}_sm120")
    with device_guard(dev):
        fn(
            q_c.view(-1).view(torch.uint32),
            qs_c.view(-1),
            k_c.view(torch.uint8).view(-1),
            ks_c.view(-1),
            v_c.view(torch.uint8).view(-1),
            vs_c.view(-1),
            o.view(-1).view(torch.uint32),
            B,
            H_q,
            H_kv,
            Sq,
            Sk,
            float(softmax_scale) * _LOG2E,
            1 if causal else 0,
            total_work,
            grid_x,
            tile_order,
            pdl,
        )
    return o


def mxfp8_attn_fwd_paged(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_pool: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_pool: torch.Tensor,
    v_chan_scale: torch.Tensor,
    qo_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    work_units: torch.Tensor,
    total_work: int,
    causal: bool,
    softmax_scale: float,
) -> torch.Tensor:
    if not (q_fp8.is_cuda and k_pool.is_cuda and v_pool.is_cuda):
        raise RuntimeError("q / k_pool / v_pool must be CUDA")
    dev = q_fp8.device
    for _name, _t in (
        ("q_scales", q_scales),
        ("k_pool", k_pool),
        ("k_chan_scale", k_chan_scale),
        ("v_pool", v_pool),
        ("v_chan_scale", v_chan_scale),
        ("qo_indptr", qo_indptr),
        ("paged_kv_indices", paged_kv_indices),
        ("paged_kv_indptr", paged_kv_indptr),
        ("paged_kv_last_page_len", paged_kv_last_page_len),
        ("work_units", work_units),
    ):
        if _t.device != dev:
            raise RuntimeError(f"mxfp8_attn_fwd_paged: {_name} must be on {dev}")
    if not (
        q_fp8.dtype == torch.float8_e4m3fn
        and k_pool.dtype == torch.float8_e4m3fn
        and v_pool.dtype == torch.float8_e4m3fn
    ):
        raise RuntimeError("q/k/v must be float8_e4m3fn")
    if not (q_scales.dtype == torch.uint8 and k_chan_scale.dtype == torch.uint8):
        raise RuntimeError("q_scales / k_chan_scale must be uint8 (UE8M0)")
    if v_chan_scale.dtype != torch.float32:
        raise RuntimeError("v_chan_scale must be fp32 [H_kv, D]")
    if not (
        qo_indptr.dtype == torch.int32
        and paged_kv_indices.dtype == torch.int32
        and paged_kv_indptr.dtype == torch.int32
        and paged_kv_last_page_len.dtype == torch.int32
        and work_units.dtype == torch.int32
    ):
        raise RuntimeError("index/length tensors must be int32")
    if q_fp8.dim() != 3:
        raise RuntimeError("q must be 3D [total_q, H_q, D]")
    if k_pool.dim() != 4:
        raise RuntimeError("k_pool must be 4D [num_pages, page_size, H_kv, D]")
    if v_pool.dim() != 4:
        raise RuntimeError("v_pool must be 4D [num_pages, D, H_kv, page_size]")

    total_q = int(q_fp8.size(0))
    H_q = int(q_fp8.size(1))
    D = int(q_fp8.size(2))
    page_size = int(k_pool.size(1))
    H_kv = int(k_pool.size(2))
    if k_pool.size(3) != D:
        raise RuntimeError("k_pool head_dim mismatch")
    if v_pool.size(1) != D:
        raise RuntimeError("v_pool head_dim mismatch")
    if v_pool.size(2) != H_kv:
        raise RuntimeError("v_pool H_kv mismatch")
    if v_pool.size(3) != page_size:
        raise RuntimeError("v_pool page_size mismatch: K and V pools must share page_size")
    if k_chan_scale.dim() != 2 or k_chan_scale.size(0) != H_kv or k_chan_scale.size(1) != D // 32:
        raise RuntimeError("k_chan_scale must be [H_kv, D/32] UE8M0")
    if v_chan_scale.dim() != 2 or v_chan_scale.size(0) != H_kv or v_chan_scale.size(1) != D:
        raise RuntimeError("v_chan_scale must be [H_kv, D] fp32")
    if page_size <= 0 or page_size % 32 != 0:
        raise RuntimeError("page_size must be a positive multiple of 32 (MXFP8 sf_vec_size)")
    if H_kv <= 0 or H_q % H_kv != 0:
        raise RuntimeError("H_q must be a multiple of H_kv (GQA)")

    sm_count, _, pdl = _attn_fast_ctx(q_fp8.device, "mxfp8_attn_fwd_paged")
    if D not in _SUPPORTED_D:
        raise RuntimeError(f"mxfp8_attn_fwd_paged launch failed: unsupported head_dim={D}")

    o = torch.empty((total_q, H_q, D), dtype=torch.bfloat16, device=q_fp8.device)
    tw = int(total_work)
    if tw <= 0 or total_q == 0:
        return o

    q_c = _contig(q_fp8)
    if (q_c.data_ptr() & 15) != 0:
        q_c = q_c.clone()
    qs_c = _contig(q_scales)
    if (qs_c.data_ptr() & 3) != 0:
        qs_c = qs_c.clone()
    k_c = _contig(k_pool)
    if k_c.numel() > 0 and (k_c.data_ptr() & 15) != 0:
        raise RuntimeError("mxfp8_attn_fwd_paged: k_pool data_ptr must be 16-byte aligned")
    ks_c = _contig(k_chan_scale)
    if (ks_c.data_ptr() & 3) != 0:
        ks_c = ks_c.clone()
    v_c = _contig(v_pool)
    if v_c.numel() > 0 and (v_c.data_ptr() & 15) != 0:
        raise RuntimeError("mxfp8_attn_fwd_paged: v_pool data_ptr must be 16-byte aligned")
    vs_c = _contig(v_chan_scale)
    if (vs_c.data_ptr() & 15) != 0:
        vs_c = vs_c.clone()
    qo_c = _contig(qo_indptr)
    kv_idx_c = _contig(paged_kv_indices) if paged_kv_indices.numel() > 0 else qo_c
    kv_ind_c = _contig(paged_kv_indptr)
    kv_last_c = _contig(paged_kv_last_page_len)
    wu_c = _contig(work_units)

    # Safe non-null placeholders if page pool has 0 pages (only possible when all kv_lens == 0)
    k_u8 = k_c.view(torch.uint8).view(-1) if k_c.numel() > 0 else q_c.view(torch.uint8).view(-1)
    v_u8 = v_c.view(torch.uint8).view(-1) if v_c.numel() > 0 else q_c.view(torch.uint8).view(-1)

    grid_x = tw

    fn = _cached_kernel(f"mxfp8_attn_paged_d{D}_sm120")
    with device_guard(dev):
        fn(
            q_c.view(-1).view(torch.uint32),
            qs_c.view(-1),
            k_u8,
            ks_c.view(-1),
            v_u8,
            vs_c.view(-1),
            qo_c.view(-1),
            kv_idx_c.view(-1),
            kv_ind_c.view(-1),
            kv_last_c.view(-1),
            wu_c.view(-1),
            o.view(-1).view(torch.uint32),
            tw,
            H_q,
            H_kv,
            page_size,
            1 if causal else 0,
            float(softmax_scale) * _LOG2E,
            grid_x,
            pdl,
        )
    return o


def mxfp8_decode_paged(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_pool: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_pool: torch.Tensor,
    v_chan_scale: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    m_partial: torch.Tensor,
    l_partial: torch.Tensor,
    o_partial: torch.Tensor,
    sync_counter: torch.Tensor,
    num_splits: int,
    target_counter: int,
    softmax_scale: float,
) -> torch.Tensor:
    if not (q_fp8.is_cuda and k_pool.is_cuda and v_pool.is_cuda):
        raise RuntimeError("q / k_pool / v_pool must be CUDA")
    dev = q_fp8.device
    for _name, _t in (
        ("q_scales", q_scales),
        ("k_pool", k_pool),
        ("k_chan_scale", k_chan_scale),
        ("v_pool", v_pool),
        ("v_chan_scale", v_chan_scale),
        ("block_table", block_table),
        ("seq_lens", seq_lens),
    ):
        if _t.device != dev:
            raise RuntimeError(f"mxfp8_decode_paged: {_name} must be on {dev}")
    if not (
        q_fp8.dtype == torch.float8_e4m3fn
        and k_pool.dtype == torch.float8_e4m3fn
        and v_pool.dtype == torch.float8_e4m3fn
    ):
        raise RuntimeError("q/k/v must be float8_e4m3fn")
    if not (q_scales.dtype == torch.uint8 and k_chan_scale.dtype == torch.uint8):
        raise RuntimeError("q_scales / k_chan_scale must be uint8 (UE8M0)")
    if v_chan_scale.dtype != torch.float32:
        raise RuntimeError("v_chan_scale must be fp32 [H_kv, D]")
    if not (block_table.dtype == torch.int32 and seq_lens.dtype == torch.int32):
        raise RuntimeError("block_table / seq_lens must be int32")
    if q_fp8.dim() != 3:
        raise RuntimeError("q must be 3D [B, H_q, D] for single-token decode")

    B = int(q_fp8.size(0))
    H_q = int(q_fp8.size(1))
    D = int(q_fp8.size(2))
    page_size = int(k_pool.size(1))
    H_kv = int(k_pool.size(2))
    max_blocks = int(block_table.size(1))
    if k_pool.size(3) != D:
        raise RuntimeError("k_pool head_dim mismatch")
    if v_pool.size(1) != D:
        raise RuntimeError("v_pool head_dim mismatch")
    if v_pool.size(2) != H_kv:
        raise RuntimeError("v_pool H_kv mismatch")
    if v_pool.size(3) != page_size:
        raise RuntimeError("v_pool page_size mismatch: K and V pools must share page_size")
    if k_chan_scale.dim() != 2 or k_chan_scale.size(0) != H_kv or k_chan_scale.size(1) != D // 32:
        raise RuntimeError("k_chan_scale must be [H_kv, D/32] UE8M0")
    if v_chan_scale.dim() != 2 or v_chan_scale.size(0) != H_kv or v_chan_scale.size(1) != D:
        raise RuntimeError("v_chan_scale must be [H_kv, D] fp32")
    if page_size <= 0 or page_size % 32 != 0:
        raise RuntimeError("page_size must be a positive multiple of 32 (MXFP8 sf_vec_size)")
    if block_table.size(0) != B or seq_lens.size(0) != B:
        raise RuntimeError("block_table/seq_lens batch mismatch")
    if H_kv <= 0 or H_q % H_kv != 0:
        raise RuntimeError("H_q must be a multiple of H_kv (GQA)")

    ns = int(num_splits)
    if ns <= 0:
        raise RuntimeError("num_splits must be >= 1")
    gqa_group = H_q // H_kv
    if gqa_group > 64:
        raise RuntimeError(f"gqa_group={gqa_group} > 64 exceeds kernel capacity")

    _, _, pdl = _attn_fast_ctx(q_fp8.device, "mxfp8_decode_paged")
    if D not in _SUPPORTED_D:
        raise RuntimeError(f"mxfp8_decode_paged launch failed: unsupported head_dim={D}")

    o = torch.empty((B, H_q, D), dtype=torch.bfloat16, device=q_fp8.device)
    if B == 0:
        return o

    q_c = _contig(q_fp8)
    if (q_c.data_ptr() & 15) != 0:
        q_c = q_c.clone()
    qs_c = _contig(q_scales)
    if (qs_c.data_ptr() & 3) != 0:
        qs_c = qs_c.clone()
    k_c = _contig(k_pool)
    if k_c.numel() > 0 and (k_c.data_ptr() & 15) != 0:
        raise RuntimeError("mxfp8_decode_paged: k_pool data_ptr must be 16-byte aligned")
    ks_c = _contig(k_chan_scale)
    if (ks_c.data_ptr() & 3) != 0:
        ks_c = ks_c.clone()
    v_c = _contig(v_pool)
    if v_c.numel() > 0 and (v_c.data_ptr() & 15) != 0:
        raise RuntimeError("mxfp8_decode_paged: v_pool data_ptr must be 16-byte aligned")
    vs_c = _contig(v_chan_scale)
    if (vs_c.data_ptr() & 15) != 0:
        vs_c = vs_c.clone()
    sl_c = _contig(seq_lens)
    bt_c = _contig(block_table) if block_table.numel() > 0 else sl_c

    k_u8 = k_c.view(torch.uint8).view(-1) if k_c.numel() > 0 else q_c.view(torch.uint8).view(-1)
    v_u8 = v_c.view(torch.uint8).view(-1) if v_c.numel() > 0 else q_c.view(torch.uint8).view(-1)

    tc = int(target_counter)
    if ns > 1:
        if (
            m_partial.numel() < B * H_q * ns
            or l_partial.numel() < B * H_q * ns
            or o_partial.numel() < B * H_q * ns * D
        ):
            raise RuntimeError("mxfp8_decode_paged: num_splits > 1 requires partial buffers sized for B * H_q * num_splits")
        if m_partial.device != dev or l_partial.device != dev or o_partial.device != dev:
            raise RuntimeError(f"mxfp8_decode_paged: partial buffers must be on {dev}")
        mp_f32 = _contig(m_partial).view(-1)
        lp_f32 = _contig(l_partial).view(-1)
        op_f32 = _contig(o_partial).view(-1)
        op_copy_back = False
        if (op_f32.data_ptr() & 15) != 0:
            op_f32 = op_f32.clone()
            op_copy_back = True
        has_sync = 1 if sync_counter.numel() > 0 else 0
        if has_sync:
            if sync_counter.device != dev or sync_counter.numel() < B * H_q:
                raise RuntimeError("mxfp8_decode_paged: sync_counter must be on same device with >= B * H_q entries")
            if tc < 0:
                # DecodePagedPlan self-resetting sync_counter sentinel: winning CTA resets sync_counter[bhq] = 0
                has_sync = 2
                tc = -tc
        sc_i32 = _contig(sync_counter).view(-1) if has_sync else sl_c.view(-1)
    else:
        # Never dereferenced when num_splits == 1; pass valid non-null CUDA placeholders (zero allocation)
        mp_f32 = vs_c.view(-1)
        lp_f32 = vs_c.view(-1)
        op_f32 = vs_c.view(-1)
        sc_i32 = sl_c.view(-1)
        has_sync = 0

    q_groups_per_kv = (gqa_group + 15) // 16
    total_wu = B * H_kv * q_groups_per_kv
    grid_x = total_wu

    fn = _cached_kernel(f"mxfp8_decode_paged_d{D}_sm120")
    with device_guard(dev):
        fn(
            q_c.view(-1).view(torch.uint32),
            qs_c.view(-1),
            k_u8,
            ks_c.view(-1),
            v_u8,
            vs_c.view(-1),
            bt_c.view(-1),
            sl_c.view(-1),
            o.view(torch.uint16).view(-1),
            mp_f32,
            lp_f32,
            op_f32,
            sc_i32,
            B,
            H_q,
            H_kv,
            max_blocks,
            ns,
            tc,
            has_sync,
            page_size,
            float(softmax_scale) * _LOG2E,
            grid_x,
            pdl,
        )
        if ns > 1 and has_sync == 0:
            if op_copy_back or op_f32.data_ptr() != o_partial.data_ptr():
                o_partial.copy_(op_f32.view_as(o_partial))
            if mp_f32.data_ptr() != m_partial.data_ptr():
                m_partial.copy_(mp_f32.view_as(m_partial))
            if lp_f32.data_ptr() != l_partial.data_ptr():
                l_partial.copy_(lp_f32.view_as(l_partial))
    return o
