"""SM120 MXFP8 paged-KV decode forward — production Python entrypoint (exact 0.3.0 contract)."""
from __future__ import annotations

import math
import os
from typing import Any, Callable, Optional

import torch

from ..._core.device_ctx import current_device_ctx, device_guard
from ..._core.loader import get_kernel, get_tuning_table, has_aot_library
from ..._core.routing import resolve_force_and_bi
from ..._ops.attention import get_decode_op
from ..._ops.attention.base import _LOG2E, _alloc_out_ptr, _contig, _finalize_out
from ..._ops.attention.sm120 import _get_raw_stream, plan_sm120_decode_paged
from . import _require_sm120

FP8_E4M3_MAX = 448.0
_SUPPORTED_D = (32, 64, 128, 256)
_KERNEL_BC = 32
_MIN_PAGE_SIZE = 32

_SPLIT_CACHE: dict[tuple[int, int, int, int, Optional[int], Optional[int], int, int, int], int] = {}
_EAGER_DECODE_SCRATCH: dict[
    tuple[int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int, int, int, int],
] = {}


def _sm_count(device=None) -> int:
    if isinstance(device, str):
        device = torch.device(device)
    return max(1, current_device_ctx(device).sm_count)


def _auto_kv_split(
    B: int,
    H_kv: int,
    device=None,
    *,
    max_blocks: Optional[int] = None,
    D: Optional[int] = None,
    H_q: Optional[int] = None,
) -> int:
    if isinstance(device, str):
        device = torch.device(device)
    ctx = current_device_ctx(device)
    arch_major = ctx.sm_major if ctx.sm_major in (9, 10, 12) else 12
    attn_cfg = get_tuning_table(arch_major)["families"]["attention"]
    q_groups = (((H_q // H_kv) + 15) >> 4) if (H_q is not None and H_kv > 0 and H_q >= H_kv) else 1
    raw_split = os.environ.get("FSO_ATTN_DECODE_SPLIT")
    cache_key = None
    if not raw_split:
        cache_key = (
            ctx.device_index,
            B,
            H_kv,
            q_groups,
            max_blocks,
            D,
            int(attn_cfg["decode_split_target_waves"]),
            int(attn_cfg.get("force_route", -1)),
            int(attn_cfg.get("batch_invariant", 0)),
        )
        cached = _SPLIT_CACHE.get(cache_key)
        if cached is not None:
            return cached

    env_split = -1
    if raw_split:
        try:
            v = int(raw_split)
            if v >= 1:
                env_split = v
        except ValueError:
            pass
    bi, force = resolve_force_and_bi(attn_cfg, force_override=env_split, arch_major=ctx.sm_major)
    if bi != 0:
        res = 1
    elif force >= 1:
        res = int(force)
    else:
        work_units = max(B * H_kv * q_groups, 1)
        sm_count = max(1, ctx.sm_count)
        # When work_units already covers >= 75% of SMs (each CTA has 2 cooperative warps),
        # skip split-K reduction overhead completely (e.g., D=128 B=16 H_kv=8 -> 128 WUs -> 1555+ GB/s).
        if work_units * 4 >= sm_count * 3:
            res = 1
        else:
            target_waves = max(1, int(attn_cfg["decode_split_target_waves"]))
            target = max(target_waves * sm_count // work_units, 1)
            # Balance KV scan work (~max_blocks / s) against single-SM L2 reduction (~s * D):
            # on RTX 5090, single-pass <=32-split reduction keeps M/L in registers; >32 splits regresses.
            is_d256 = (D == 256)
            s_cap = 32 if (D is not None and D >= 128) else 64
            if max_blocks is not None and max_blocks > 0:
                mb = int(max_blocks)
                k_factor = 4 if is_d256 else 8
                s_red = max(1, math.isqrt(k_factor * mb))
                s_cap = min(s_cap, mb, s_red)
            elif is_d256:
                s_cap = 16
            target = min(target, s_cap)
            s = 1
            while s * 2 <= target:
                s *= 2
            res = s

    if cache_key is not None:
        if len(_SPLIT_CACHE) >= 256:
            _SPLIT_CACHE.clear()
        _SPLIT_CACHE[cache_key] = res
    return res


def _get_eager_or_capture_decode_scratch(
    dev: torch.device,
    dev_idx: int,
    stream_handle: int,
    B: int,
    H_q: int,
    ns: int,
    D: int,
) -> tuple[
    Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    int,
    int,
    int,
    int,
]:
    """Return `(keep_refs, mp_ptr, lp_ptr, op_ptr, sc_ptr)` with self-resetting `sync_counter`."""
    need_m = B * H_q * ns
    need_o = need_m * D
    need_sc = B * H_q
    if torch.cuda.current_device() != dev_idx:
        with device_guard(dev):
            capturing = torch.cuda.is_current_stream_capturing()
    else:
        capturing = torch.cuda.is_current_stream_capturing()

    if capturing:
        mp = torch.empty(need_m, dtype=torch.float32, device=dev)
        lp = torch.empty(need_m, dtype=torch.float32, device=dev)
        op = torch.empty(need_o, dtype=torch.float32, device=dev)
        sc = torch.zeros(need_sc, dtype=torch.int32, device=dev)
        return (mp, lp, op, sc), mp.data_ptr(), lp.data_ptr(), op.data_ptr(), sc.data_ptr()

    key = (dev_idx, stream_handle)
    entry = _EAGER_DECODE_SCRATCH.get(key)
    if entry is not None and entry[4] >= need_m and entry[5] >= need_o and entry[6] >= need_sc:
        return None, entry[7], entry[8], entry[9], entry[10]

    m_cap = max(need_m, 1024)
    o_cap = max(need_o, 1024 * 128)
    sc_cap = max(need_sc, 256)
    mp = torch.empty(m_cap, dtype=torch.float32, device=dev)
    lp = torch.empty(m_cap, dtype=torch.float32, device=dev)
    op = torch.empty(o_cap, dtype=torch.float32, device=dev)
    sc = torch.zeros(sc_cap, dtype=torch.int32, device=dev)
    mp_ptr = mp.data_ptr()
    lp_ptr = lp.data_ptr()
    op_ptr = op.data_ptr()
    sc_ptr = sc.data_ptr()
    if len(_EAGER_DECODE_SCRATCH) >= 16:
        _EAGER_DECODE_SCRATCH.clear()
    _EAGER_DECODE_SCRATCH[key] = (mp, lp, op, sc, m_cap, o_cap, sc_cap, mp_ptr, lp_ptr, op_ptr, sc_ptr)
    return None, mp_ptr, lp_ptr, op_ptr, sc_ptr


def _raise_decode_non_contiguous(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_cache_fp8: torch.Tensor,
    v_chan_scale: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    for _name, _t in (
        ("q_fp8", q_fp8), ("q_scales", q_scales),
        ("k_cache_fp8", k_cache_fp8), ("k_chan_scale", k_chan_scale),
        ("v_cache_fp8", v_cache_fp8), ("v_chan_scale", v_chan_scale),
        ("block_table", block_table), ("seq_lens", seq_lens),
    ):
        if not _t.is_contiguous():
            raise ValueError(
                f"DecodePagedPlan.run: {_name} must be contiguous; "
                f"call .contiguous() before run() or use mxfp8_decode_paged_fwd"
            )


def mxfp8_decode_paged_fwd(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_cache_fp8: torch.Tensor,
    v_chan_scale: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    softmax_scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    kv_split_k: Optional[int] = None,
) -> torch.Tensor:
    _require_sm120("mxfp8_decode_paged_fwd", q_fp8)
    if not (q_fp8.is_cuda and k_cache_fp8.is_cuda and v_cache_fp8.is_cuda):
        raise RuntimeError("q / k_pool / v_pool must be CUDA")

    op = get_decode_op(q_fp8.device)
    dev, B, H_q, H_kv, D, max_blocks, page_size, gqa_group = op.validate_inputs(
        q_fp8, q_scales, k_cache_fp8, k_chan_scale, v_cache_fp8, v_chan_scale, block_table, seq_lens
    )
    if D not in _SUPPORTED_D:
        raise NotImplementedError(f"head_dim must be in {_SUPPORTED_D}; got D={D}")

    scale_log2 = ((1.0 / math.sqrt(D)) if softmax_scale is None else float(softmax_scale)) * _LOG2E
    if kv_split_k is None:
        ns = _auto_kv_split(B, H_kv, device=dev, max_blocks=max_blocks, D=D, H_q=H_q)
    else:
        ns = int(kv_split_k)
        if ns < 1:
            raise RuntimeError("num_splits must be >= 1")

    o, o_ptr, needs_copy = _alloc_out_ptr((B, H_q, D), dev, out)
    if B == 0:
        return _finalize_out(o, out, needs_copy)

    q_c = _contig(q_fp8)
    q_ptr = q_c.data_ptr()
    if q_ptr & 15:
        q_c = q_c.clone()
        q_ptr = q_c.data_ptr()

    qs_c = _contig(q_scales)
    qs_ptr = qs_c.data_ptr()
    if qs_ptr & 3:
        qs_c = qs_c.clone()
        qs_ptr = qs_c.data_ptr()

    k_c = _contig(k_cache_fp8)
    k_ptr = k_c.data_ptr()
    if not k_ptr or int(k_c.size(0)) == 0:
        k_ptr = q_ptr
    elif (k_ptr & 15) and k_c.numel() > 0:
        raise RuntimeError("mxfp8_decode_paged: k_pool data_ptr must be 16-byte aligned")

    ks_c = _contig(k_chan_scale)
    ks_ptr = ks_c.data_ptr()
    if ks_ptr & 3:
        ks_c = ks_c.clone()
        ks_ptr = ks_c.data_ptr()

    v_c = _contig(v_cache_fp8)
    v_ptr = v_c.data_ptr()
    if not v_ptr or int(v_c.size(0)) == 0:
        v_ptr = q_ptr
    elif (v_ptr & 15) and v_c.numel() > 0:
        raise RuntimeError("mxfp8_decode_paged: v_pool data_ptr must be 16-byte aligned")

    vs_c = _contig(v_chan_scale)
    vs_ptr = vs_c.data_ptr()
    if vs_ptr & 15:
        vs_c = vs_c.clone()
        vs_ptr = vs_c.data_ptr()

    sl_c = _contig(seq_lens)
    sl_ptr = sl_c.data_ptr()
    bt_c = _contig(block_table)
    bt_ptr = bt_c.data_ptr() or sl_ptr

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream_handle = _get_raw_stream(dev_idx)

    keep_scratch = None
    if ns > 1:
        keep_scratch, mp_ptr, lp_ptr, op_ptr, sc_ptr = _get_eager_or_capture_decode_scratch(
            dev, dev_idx, stream_handle, B, H_q, ns, D
        )
        has_sync = 2
        tc = ns
    else:
        mp_ptr = vs_ptr
        lp_ptr = vs_ptr
        op_ptr = vs_ptr
        sc_ptr = sl_ptr
        has_sync = 0
        tc = 1

    grid_x = B * H_kv * ((gqa_group + 15) >> 4)
    fn = op._get_fn(D)  # type: ignore[attr-defined]
    pdl = op._pdl  # type: ignore[attr-defined]
    if torch.cuda.current_device() != dev_idx:
        with device_guard(dev):
            fn(
                q_ptr, qs_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr, bt_ptr, sl_ptr,
                o_ptr, mp_ptr, lp_ptr, op_ptr, sc_ptr,
                B, H_q, H_kv, max_blocks, ns, tc, has_sync, page_size,
                scale_log2, grid_x, pdl, stream_handle,
            )
    else:
        fn(
            q_ptr, qs_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr, bt_ptr, sl_ptr,
            o_ptr, mp_ptr, lp_ptr, op_ptr, sc_ptr,
            B, H_q, H_kv, max_blocks, ns, tc, has_sync, page_size,
            scale_log2, grid_x, pdl, stream_handle,
        )
    _ = keep_scratch
    return _finalize_out(o, out, needs_copy)


class DecodePagedPlan:
    def __init__(
        self,
        *,
        B: int,
        H_q: int,
        H_kv: int,
        D: int,
        max_blocks: int,
        kv_split_k: Optional[int] = None,
        device: str | torch.device = "cuda",
    ):
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        _require_sm120("DecodePagedPlan", dev)
        if D not in _SUPPORTED_D:
            raise NotImplementedError(f"head_dim must be in {_SUPPORTED_D}; got D={D}")
        if H_kv <= 0 or H_q % H_kv != 0:
            raise ValueError(f"H_q={H_q} must be a positive multiple of H_kv={H_kv}")
        gqa_group = H_q // H_kv
        if gqa_group > 64:
            raise NotImplementedError(f"gqa_group={gqa_group} > 64 exceeds kernel M-row capacity (kBr=64)")
        if kv_split_k is None:
            kv_split_k = _auto_kv_split(B, H_kv, device=dev, max_blocks=max_blocks, D=D, H_q=H_q)

        ns = int(kv_split_k)
        if ns < 1:
            raise ValueError(f"kv_split_k must be >= 1, got {ns}")
        self.B = int(B)
        self.H_q = int(H_q)
        self.H_kv = int(H_kv)
        self.D = int(D)
        self.max_blocks = int(max_blocks)
        self.kv_split_k = ns
        self._captured = False
        self._device = dev
        self._dev_idx = int(dev.index) if dev.index is not None else 0
        self._gqa_group = gqa_group
        self._op = get_decode_op(dev)
        self._pdl = int(getattr(self._op, "_pdl", 1))
        self._fn: Optional[Callable[..., Any]] = (
            get_kernel(f"mxfp8_decode_paged_d{D}_sm120", 12) if has_aot_library(12) else None
        )
        self.launch_plan = plan_sm120_decode_paged(
            self.B, self.H_q, self.H_kv, self.D, ctx=self._op.ctx, max_blocks=self.max_blocks, kv_split_k=ns
        )
        self.workspace_spec = self.launch_plan.workspace
        self.workspace_bytes = self.launch_plan.workspace.size_bytes
        self._grid_x = int(self.launch_plan.grid[0])
        self._default_scale_log2 = float((1.0 / math.sqrt(D)) * _LOG2E)
        self._out_shape = (self.B, self.H_q, self.D)
        self._ns = ns

        if ns > 1:
            self._m_partial = torch.empty(B, H_q, ns, dtype=torch.float32, device=dev)
            self._l_partial = torch.empty(B, H_q, ns, dtype=torch.float32, device=dev)
            self._o_partial = torch.empty(B, H_q, ns, D, dtype=torch.float32, device=dev)
            self._sync_counter = torch.zeros(B, H_q, dtype=torch.int32, device=dev)
            self._expected_counter = 0
            self._m_flat = self._m_partial.view(-1)
            self._l_flat = self._l_partial.view(-1)
            self._o_flat = self._o_partial.view(-1)
            self._sc_flat = self._sync_counter.view(-1)
            self._has_sync = 2
            self._tc = ns
        else:
            self._m_partial = torch.empty(0, dtype=torch.float32, device=dev)
            self._l_partial = torch.empty(0, dtype=torch.float32, device=dev)
            self._o_partial = torch.empty(0, dtype=torch.float32, device=dev)
            self._sync_counter = torch.empty(0, dtype=torch.int32, device=dev)
            self._expected_counter = 0
            dummy = torch.empty(4, dtype=torch.float32, device=dev)
            self._m_flat = dummy
            self._l_flat = dummy
            self._o_flat = dummy
            self._sc_flat = dummy.view(torch.int32)
            self._has_sync = 0
            self._tc = 1

        self._mp_ptr = int(self._m_flat.data_ptr())
        self._lp_ptr = int(self._l_flat.data_ptr())
        self._op_ptr = int(self._o_flat.data_ptr())
        self._sc_ptr = int(self._sc_flat.data_ptr())

    def run(
        self,
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        k_cache_fp8: torch.Tensor,
        k_chan_scale: torch.Tensor,
        v_cache_fp8: torch.Tensor,
        v_chan_scale: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        softmax_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dev = self._device
        if not (
            q_fp8.device == dev
            and q_scales.device == dev
            and k_cache_fp8.device == dev
            and k_chan_scale.device == dev
            and v_cache_fp8.device == dev
            and v_chan_scale.device == dev
            and block_table.device == dev
            and seq_lens.device == dev
        ):
            raise RuntimeError(f"DecodePagedPlan.run: all input tensors must be on {dev}")

        if not (
            q_fp8.dtype == torch.float8_e4m3fn
            and k_cache_fp8.dtype == torch.float8_e4m3fn
            and v_cache_fp8.dtype == torch.float8_e4m3fn
            and q_scales.dtype == torch.uint8
            and k_chan_scale.dtype == torch.uint8
            and v_chan_scale.dtype == torch.float32
            and block_table.dtype == torch.int32
            and seq_lens.dtype == torch.int32
        ):
            raise ValueError("DecodePagedPlan.run: invalid input dtype")

        if not (
            q_fp8.is_contiguous()
            and q_scales.is_contiguous()
            and k_cache_fp8.is_contiguous()
            and k_chan_scale.is_contiguous()
            and v_cache_fp8.is_contiguous()
            and v_chan_scale.is_contiguous()
            and block_table.is_contiguous()
            and seq_lens.is_contiguous()
        ):
            _raise_decode_non_contiguous(
                q_fp8, q_scales, k_cache_fp8, k_chan_scale,
                v_cache_fp8, v_chan_scale, block_table, seq_lens,
            )

        scale_log2 = self._default_scale_log2 if softmax_scale is None else float(softmax_scale) * _LOG2E
        k_shape = k_cache_fp8.shape
        if len(k_shape) != 4:
            raise ValueError(f"DecodePagedPlan.run: k_cache_fp8 must be 4D, got {tuple(k_shape)}")
        num_pages, page_size, k_hkv, k_d = int(k_shape[0]), int(k_shape[1]), int(k_shape[2]), int(k_shape[3])
        if page_size <= 0 or (page_size & (_MIN_PAGE_SIZE - 1)) != 0:
            raise NotImplementedError(
                f"page_size={page_size} must be a positive multiple of {_MIN_PAGE_SIZE} (MXFP8 sf_vec_size)."
            )

        out_shape = self._out_shape
        if (
            q_fp8.shape != out_shape
            or k_hkv != self.H_kv
            or k_d != self.D
            or v_cache_fp8.shape != (num_pages, self.D, self.H_kv, page_size)
            or k_chan_scale.shape != (self.H_kv, self.D >> 5)
            or v_chan_scale.shape != (self.H_kv, self.D)
            or q_scales.numel() != self.B * self.H_kv * (self.D >> 5)
            or block_table.shape != (self.B, self.max_blocks)
            or seq_lens.shape != (self.B,)
        ):
            raise ValueError("DecodePagedPlan.run: input tensor shapes do not match planned dimensions")
        if out is None:
            o = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
            o_ptr = o.data_ptr()
            needs_copy = False
        else:
            o_ptr = out.data_ptr()
            if (
                out.device == dev
                and out.dtype == torch.bfloat16
                and out.shape == out_shape
                and out.is_contiguous()
                and (o_ptr & 15) == 0
            ):
                o = out
                needs_copy = False
            else:
                o = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
                o_ptr = o.data_ptr()
                needs_copy = True

        if self.B == 0:
            if needs_copy and out is not None:
                out.copy_(o)
                return out
            return o

        q_ptr = q_fp8.data_ptr()
        if q_ptr & 15:
            q_fp8 = q_fp8.clone()
            q_ptr = q_fp8.data_ptr()

        qs_ptr = q_scales.data_ptr()
        if qs_ptr & 3:
            q_scales = q_scales.clone()
            qs_ptr = q_scales.data_ptr()

        k_ptr = k_cache_fp8.data_ptr()
        if not k_ptr or int(k_shape[0]) == 0:
            k_ptr = q_ptr
        elif (k_ptr & 15) and k_cache_fp8.numel() > 0:
            raise RuntimeError("mxfp8_decode_paged: k_pool data_ptr must be 16-byte aligned")

        ks_ptr = k_chan_scale.data_ptr()
        if ks_ptr & 3:
            k_chan_scale = k_chan_scale.clone()
            ks_ptr = k_chan_scale.data_ptr()

        v_ptr = v_cache_fp8.data_ptr()
        if not v_ptr or int(v_cache_fp8.size(0)) == 0:
            v_ptr = q_ptr
        elif (v_ptr & 15) and v_cache_fp8.numel() > 0:
            raise RuntimeError("mxfp8_decode_paged: v_pool data_ptr must be 16-byte aligned")

        vs_ptr = v_chan_scale.data_ptr()
        if vs_ptr & 15:
            v_chan_scale = v_chan_scale.clone()
            vs_ptr = v_chan_scale.data_ptr()

        sl_ptr = seq_lens.data_ptr()
        bt_ptr = block_table.data_ptr() or sl_ptr

        fn = self._fn
        if fn is None:
            fn = get_kernel(f"mxfp8_decode_paged_d{self.D}_sm120", 12)
            self._fn = fn

        dev_idx = self._dev_idx
        stream_handle = _get_raw_stream(dev_idx)
        pdl = int(getattr(self._op, "_pdl", self._pdl))
        if torch.cuda.current_device() != dev_idx:
            with device_guard(dev):
                fn(
                    q_ptr, qs_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr, bt_ptr, sl_ptr,
                    o_ptr, self._mp_ptr, self._lp_ptr, self._op_ptr, self._sc_ptr,
                    self.B, self.H_q, self.H_kv, self.max_blocks,
                    self._ns, self._tc, self._has_sync, page_size,
                    scale_log2, self._grid_x, pdl, stream_handle,
                )
        else:
            fn(
                q_ptr, qs_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr, bt_ptr, sl_ptr,
                o_ptr, self._mp_ptr, self._lp_ptr, self._op_ptr, self._sc_ptr,
                self.B, self.H_q, self.H_kv, self.max_blocks,
                self._ns, self._tc, self._has_sync, page_size,
                scale_log2, self._grid_x, pdl, stream_handle,
            )

        if needs_copy and out is not None:
            out.copy_(o)
            return out
        return o


def plan_decode_paged(
    *,
    B: int,
    H_q: int,
    H_kv: int,
    D: int,
    max_blocks: int,
    kv_split_k: Optional[int] = None,
    device: str | torch.device = "cuda",
) -> DecodePagedPlan:
    return DecodePagedPlan(
        B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=max_blocks, kv_split_k=kv_split_k, device=device
    )


def _ue8m0_pack(log2_scale: torch.Tensor) -> torch.Tensor:
    e = log2_scale.clamp(-127, 127).round().to(torch.int32)
    return (e + 127).to(torch.uint8)


def quantize_q_grouped(q_bf16: torch.Tensor, n_kv_heads: int, block: int = 32):
    if q_bf16.dim() != 3:
        raise ValueError(f"quantize_q_grouped expects 3D [B, H_q, D], got {tuple(q_bf16.shape)}")
    B, H_q, D = q_bf16.shape
    if n_kv_heads <= 0 or H_q % n_kv_heads != 0:
        raise ValueError(f"H_q={H_q} must be a positive multiple of n_kv_heads={n_kv_heads}")
    if block <= 0 or D % block != 0:
        raise ValueError(f"D={D} must be a positive multiple of block={block}")
    gqa = H_q // n_kv_heads
    n_kblk = D // block
    q3 = q_bf16.float().reshape(B, n_kv_heads, gqa, n_kblk, block)
    amax = q3.abs().amax(dim=(2, 4)).clamp_min(1e-30)
    log2_s = torch.ceil(torch.log2(amax / FP8_E4M3_MAX))
    sb = _ue8m0_pack(log2_s)
    sf = torch.pow(2.0, log2_s.to(torch.float32))
    sc = sf.unsqueeze(2).unsqueeze(-1)
    qf = (q3 / sc).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).reshape(B, H_q, D)
    return qf, sb


def compute_v_chan_scale(v_bf16: torch.Tensor) -> torch.Tensor:
    H_kv = v_bf16.size(-2)
    D = v_bf16.size(-1)
    V_f32 = v_bf16.float().reshape(-1, H_kv, D)
    amax = V_f32.abs().amax(dim=0).clamp_min(1e-30)
    return (amax / FP8_E4M3_MAX).to(torch.float32).contiguous()


def compute_k_chan_scale(k_bf16: torch.Tensor, block: int = 32) -> torch.Tensor:
    H_kv = k_bf16.size(-2)
    D = k_bf16.size(-1)
    n_kblk = D // block
    K_f32 = k_bf16.float().reshape(-1, H_kv, n_kblk, block)
    amax = K_f32.abs().amax(dim=(0, 3)).clamp_min(1e-30)
    log2_s = torch.ceil(torch.log2(amax / FP8_E4M3_MAX))
    return _ue8m0_pack(log2_s).contiguous()


def quantize_kv_to_paged(
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    page_size: int,
    block: int = 32,
    k_chan_scale: Optional[torch.Tensor] = None,
    v_chan_scale: Optional[torch.Tensor] = None,
):
    if k_bf16.dim() != 4:
        raise ValueError(f"quantize_kv_to_paged expects 4D [B, S, H_kv, D], got {tuple(k_bf16.shape)}")
    B, S, H_kv, D = k_bf16.shape
    if v_bf16.shape != (B, S, H_kv, D):
        raise ValueError(f"v_bf16 shape {tuple(v_bf16.shape)} != expected {(B, S, H_kv, D)}")
    if page_size <= 0 or S % page_size != 0:
        raise ValueError(f"S={S} must be a multiple of page_size={page_size}")
    if block <= 0 or D % block != 0:
        raise ValueError(f"D={D} must be a multiple of block={block}")
    n_pages = S // page_size

    if k_chan_scale is None:
        k_chan_scale = compute_k_chan_scale(k_bf16, block=block)
    if v_chan_scale is None:
        v_chan_scale = compute_v_chan_scale(v_bf16)

    log2_k = k_chan_scale.to(torch.int32) - 127
    sfk = torch.pow(2.0, log2_k.to(torch.float32))
    scale_k = sfk.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
    Kq = (k_bf16.float().reshape(B, S, H_kv, D // block, block) / scale_k).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    K_cache = Kq.reshape(B, n_pages, page_size, H_kv, D)

    V_f32 = v_bf16.float()
    Vq = (V_f32 / v_chan_scale.unsqueeze(0).unsqueeze(0)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    V_cache = Vq.reshape(B, n_pages, page_size, H_kv, D).permute(0, 1, 4, 3, 2).contiguous()
    return K_cache, k_chan_scale, V_cache, v_chan_scale



def compute_dynamic_split_plan_cpu(
    seq_lens: list[int] | tuple[int, ...] | torch.Tensor,
    *,
    H_q: int,
    H_kv: int,
    D: int,
    num_sms: int = 170,
    max_ctas: Optional[int] = None,
    force_unsplit: bool = False,
) -> dict[str, Any]:
    """Exact CPU reference twin of `mxfp8_decode_plan_splits_sm120` (for testing & diagnostics).

    Returns a dict with:
      - `total_ctas`: number of active CTAs emitted into `work_table`
      - `partial_stride`: partial slots allocated per Q head
      - `best_chunk`: chosen KV-tile chunk size (`-1` if unsplit)
      - `total_split_slots`: sum of splits over split requests (`s_b > 1`)
      - `splits_per_req`: list[int] of length B
      - `work_table`: list[tuple[int, int, int, int]] of length `total_ctas` (packed uint32 descriptors)
    """
    if isinstance(seq_lens, torch.Tensor):
        sls = [int(x) for x in seq_lens.detach().cpu().tolist()]
    else:
        sls = [int(x) for x in seq_lens]
    B = len(sls)
    if H_kv <= 0 or H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be a positive multiple of H_kv={H_kv}")
    gqa = H_q // H_kv
    if gqa > 64:
        raise NotImplementedError(f"gqa_group={gqa} > 64 exceeds kernel M-row capacity")
    q_groups = (gqa + 15) >> 4
    h_wu = H_kv * q_groups
    g_end = min(gqa, 16)
    sm_count = max(1, int(num_sms))
    min_ctas = max(1, B * h_wu) if B > 0 else 0
    if max_ctas is None:
        max_ctas_i = max(min_ctas, 2 * sm_count) if B > 0 else 0
    else:
        max_ctas_i = int(max_ctas)
        if B > 0 and max_ctas_i < min_ctas:
            raise ValueError(f"max_ctas={max_ctas_i} must be >= B * H_kv * ceil(GQA/16) = {min_ctas}")
    partial_stride = max(1, max_ctas_i // h_wu) if B > 0 else 1

    if B == 0:
        return {
            "total_ctas": 0,
            "partial_stride": partial_stride,
            "best_chunk": -1,
            "total_split_slots": 0,
            "splits_per_req": [],
            "work_table": [],
        }

    nbs = [((sl + _KERNEL_BC - 1) >> 5) if sl > 0 else 0 for sl in sls]
    if B > 4096 or force_unsplit or min_ctas >= max_ctas_i or partial_stride < 2:
        rows: list[tuple[int, int, int, int]] = []
        for b, nb in enumerate(nbs):
            for h_kv in range(H_kv):
                for q_grp in range(q_groups):
                    w0 = (b & 0xFFFF) | ((h_kv & 0xFF) << 16) | ((q_grp & 0xFF) << 24)
                    w1 = (nb & 0xFFFF) << 16
                    w2 = 1 << 16
                    rows.append((w0, w1, w2, 0))
        return {
            "total_ctas": len(rows),
            "partial_stride": partial_stride,
            "best_chunk": -1,
            "total_split_slots": 0,
            "splits_per_req": [1] * B,
            "work_table": rows,
        }

    sum_n = sum(nbs)
    max_n = max(nbs)
    s_per_req_cap = 32 if D >= 128 else 64
    best_c = 0x7FFFFFFF

    if max_n > 4:
        alpha_cta = 1.5
        alpha_sync = 4.5
        beta_red = 0.10 * float(g_end)
        g_bw = max(16.0, 0.75 * float(sm_count))

        cands: list[int] = [0x7FFFFFFF]
        c_cur = 4
        for idx in range(1, 48):
            cands.append(c_cur)
            nxt = c_cur + (c_cur >> 2)
            c_cur = nxt if nxt > c_cur else c_cur + 1

        best_cost = 1e30
        for ci, c_val in enumerate(cands):
            if ci > 0 and c_val >= max_n:
                continue
            tot_s = 0
            tot_active_s = 0
            tot_split_slots = 0
            max_req_t = 0.0
            max_red_t = 0.0
            for nb in nbs:
                if nb == 0:
                    tot_s += 1
                    continue
                if nb > c_val:
                    sb = min(s_per_req_cap, (nb + c_val - 1) // c_val)
                else:
                    sb = 1
                tot_s += sb
                tot_active_s += sb
                w = (nb + sb - 1) // sb
                t_b = float(w)
                if sb > 1:
                    tot_split_slots += sb
                    red = alpha_sync + beta_red * float(sb)
                    if red > max_red_t:
                        max_red_t = red
                    t_b += red
                if t_b > max_req_t:
                    max_req_t = t_b

            if tot_s * h_wu > max_ctas_i or tot_split_slots > partial_stride:
                continue
            n_act = h_wu * tot_active_s
            t_bw = (float(h_wu * sum_n) + alpha_cta * float(n_act)) / g_bw + max_red_t
            cost = max(max_req_t, t_bw)
            waves = (n_act + sm_count - 1) // sm_count
            if waves > 1:
                cost += 0.5 * float(waves - 1)
            if cost < best_cost - 1e-4 or (cost <= best_cost + 1e-4 and c_val > best_c):
                best_cost = cost
                best_c = c_val

    splits_per_req: list[int] = []
    for nb in nbs:
        if nb > best_c:
            splits_per_req.append(min(s_per_req_cap, (nb + best_c - 1) // best_c))
        else:
            splits_per_req.append(1)

    split_rows: list[tuple[int, int, int, int]] = []
    unsplit_rows: list[tuple[int, int, int, int]] = []
    run_spl = 0
    for b, (nb, sb) in enumerate(zip(nbs, splits_per_req)):
        if sb > 1:
            q_t = nb // sb
            r_t = nb - q_t * sb
            for sp in range(sb):
                if sp < r_t:
                    k_len = q_t + 1
                    k_st = sp * k_len
                else:
                    k_len = q_t
                    k_st = r_t * (q_t + 1) + (sp - r_t) * q_t
                k_en = k_st + k_len
                for h_kv in range(H_kv):
                    for q_grp in range(q_groups):
                        w0 = (b & 0xFFFF) | ((h_kv & 0xFF) << 16) | ((q_grp & 0xFF) << 24)
                        w1 = (k_st & 0xFFFF) | ((k_en & 0xFFFF) << 16)
                        w2 = (sp & 0xFFFF) | ((sb & 0xFFFF) << 16)
                        split_rows.append((w0, w1, w2, run_spl))
            run_spl += sb
        else:
            for h_kv in range(H_kv):
                for q_grp in range(q_groups):
                    w0 = (b & 0xFFFF) | ((h_kv & 0xFF) << 16) | ((q_grp & 0xFF) << 24)
                    w1 = (nb & 0xFFFF) << 16
                    w2 = 1 << 16
                    unsplit_rows.append((w0, w1, w2, 0))

    work_table = split_rows + unsplit_rows
    return {
        "total_ctas": len(work_table),
        "partial_stride": partial_stride,
        "best_chunk": -1 if best_c == 0x7FFFFFFF else best_c,
        "total_split_slots": run_spl,
        "splits_per_req": splits_per_req,
        "work_table": work_table,
    }


class DecodeDynamicSplitPlan:
    """CUDA-Graph-native step-level dynamic KV Split-K plan for SM120 MXFP8 paged decode.

    Workflow (reusable across all attention layers in a decode step, matching keel replanning):
      1. Allocate once per graph bucket:
           plan = plan_decode_dynamic_split(B=B, H_q=H_q, H_kv=H_kv, D=D, max_blocks=mb, device=dev)
      2. Once per decode step (before graph replay, or even captured inside the graph):
           plan.replan(seq_lens)
      3. Per layer (inside CUDA Graph, static grid, zero dynamic allocation, zero host sync):
           out = plan.run(q_fp8, q_scales, k_cache, k_cs, v_cache, v_cs, block_table, seq_lens, out=out)
    """

    def __init__(
        self,
        *,
        B: int,
        H_q: int,
        H_kv: int,
        D: int,
        max_blocks: int,
        page_size: int = 32,
        max_ctas: Optional[int] = None,
        device: str | torch.device = "cuda",
    ) -> None:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        _require_sm120("DecodeDynamicSplitPlan", dev)
        if D not in _SUPPORTED_D:
            raise NotImplementedError(f"head_dim must be in {_SUPPORTED_D}; got D={D}")
        if H_kv <= 0 or H_q % H_kv != 0:
            raise ValueError(f"H_q={H_q} must be a positive multiple of H_kv={H_kv}")
        if page_size <= 0 or (page_size & (_MIN_PAGE_SIZE - 1)) != 0:
            raise NotImplementedError(
                f"page_size={page_size} must be a positive multiple of {_MIN_PAGE_SIZE}"
            )
        gqa_group = H_q // H_kv
        if gqa_group > 64:
            raise NotImplementedError(f"gqa_group={gqa_group} > 64 exceeds kernel M-row capacity (kBr=64)")
        if B < 0 or B > 65535:
            raise ValueError(f"B={B} must be in [0, 65535]")

        ctx = current_device_ctx(dev)
        arch_major = ctx.sm_major if ctx.sm_major in (9, 10, 12) else 12
        attn_cfg = get_tuning_table(arch_major)["families"]["attention"]
        bi, _ = resolve_force_and_bi(attn_cfg, force_override=-1, arch_major=ctx.sm_major)

        q_groups = (gqa_group + 15) >> 4
        h_wu = H_kv * q_groups
        sm_count = max(1, int(ctx.sm_count))
        min_ctas = max(1, int(B) * h_wu) if B > 0 else 1
        if max_ctas is None:
            grid_cap = max(min_ctas, 2 * sm_count)
        else:
            grid_cap = int(max_ctas)
            if B > 0 and grid_cap < min_ctas:
                raise ValueError(
                    f"max_ctas={grid_cap} must be >= B * H_kv * ceil(GQA/16) = {min_ctas}"
                )
        partial_stride = max(1, grid_cap // h_wu)

        self.B = int(B)
        self.H_q = int(H_q)
        self.H_kv = int(H_kv)
        self.D = int(D)
        self.max_blocks = int(max_blocks)
        self.page_size = int(page_size)
        self.max_ctas = int(grid_cap)
        self.partial_stride = int(partial_stride)

        self._device = dev
        self._dev_idx = int(dev.index) if dev.index is not None else 0
        self._sm_count = sm_count
        self._gqa_group = gqa_group
        self._force_unsplit = 1 if bi != 0 else 0
        self._op = get_decode_op(dev)
        self._pdl = int(getattr(self._op, "_pdl", 1))
        self._default_scale_log2 = float((1.0 / math.sqrt(D)) * _LOG2E)
        self._out_shape = (self.B, self.H_q, self.D)
        self._planned = False

        self._plan_fn: Optional[Callable[..., Any]] = (
            get_kernel("mxfp8_decode_plan_splits_sm120", 12) if has_aot_library(12) else None
        )
        self._dyn_fn: Optional[Callable[..., Any]] = (
            get_kernel(f"mxfp8_decode_paged_dyn_d{self.D}_sm120", 12) if has_aot_library(12) else None
        )

        # Fixed-address device metadata & partial workspace (zero dynamic allocation during replay)
        self._work_table = torch.zeros((self.max_ctas, 4), dtype=torch.int32, device=dev)
        self._plan_header = torch.zeros((4,), dtype=torch.int32, device=dev)
        self._m_partial = torch.empty((self.H_q, self.partial_stride), dtype=torch.float32, device=dev)
        self._l_partial = torch.empty((self.H_q, self.partial_stride), dtype=torch.float32, device=dev)
        self._o_partial = torch.empty((self.H_q, self.partial_stride, self.D), dtype=torch.float32, device=dev)
        self._sync_counter = torch.zeros((max(1, self.B), self.H_q), dtype=torch.int32, device=dev)

        self._wt_ptr = int(self._work_table.data_ptr())
        self._hdr_ptr = int(self._plan_header.data_ptr())
        self._mp_ptr = int(self._m_partial.data_ptr())
        self._lp_ptr = int(self._l_partial.data_ptr())
        self._op_ptr = int(self._o_partial.data_ptr())
        self._sc_ptr = int(self._sync_counter.data_ptr())

    def replan(self, seq_lens: torch.Tensor) -> None:
        """Recompute dynamic per-request split schedule on GPU from live `seq_lens` (zero host sync)."""
        if self.B == 0:
            self._planned = True
            return
        if seq_lens.device != self._device:
            raise RuntimeError(f"DecodeDynamicSplitPlan.replan: seq_lens must be on {self._device}")
        if seq_lens.dtype != torch.int32 or seq_lens.shape != (self.B,):
            raise ValueError(
                f"DecodeDynamicSplitPlan.replan: expected int32 seq_lens of shape ({self.B},), "
                f"got {seq_lens.dtype} {tuple(seq_lens.shape)}"
            )
        if not seq_lens.is_contiguous():
            raise ValueError("DecodeDynamicSplitPlan.replan: seq_lens must be contiguous")

        plan_fn = self._plan_fn
        if plan_fn is None:
            plan_fn = get_kernel("mxfp8_decode_plan_splits_sm120", 12)
            self._plan_fn = plan_fn

        dev_idx = self._dev_idx
        stream_handle = _get_raw_stream(dev_idx)
        sl_ptr = int(seq_lens.data_ptr())
        if torch.cuda.current_device() != dev_idx:
            with device_guard(self._device):
                plan_fn(
                    sl_ptr, self._wt_ptr, self._hdr_ptr,
                    self.B, self.H_q, self.H_kv, self.D,
                    self._sm_count, self.max_ctas, self.partial_stride, self._force_unsplit,
                    stream_handle,
                )
        else:
            plan_fn(
                sl_ptr, self._wt_ptr, self._hdr_ptr,
                self.B, self.H_q, self.H_kv, self.D,
                self._sm_count, self.max_ctas, self.partial_stride, self._force_unsplit,
                stream_handle,
            )
        self._planned = True

    def run(
        self,
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        k_cache_fp8: torch.Tensor,
        k_chan_scale: torch.Tensor,
        v_cache_fp8: torch.Tensor,
        v_chan_scale: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        softmax_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dev = self._device
        if not (
            q_fp8.device == dev
            and q_scales.device == dev
            and k_cache_fp8.device == dev
            and k_chan_scale.device == dev
            and v_cache_fp8.device == dev
            and v_chan_scale.device == dev
            and block_table.device == dev
            and seq_lens.device == dev
        ):
            raise RuntimeError(f"DecodeDynamicSplitPlan.run: all input tensors must be on {dev}")

        if not (
            q_fp8.dtype == torch.float8_e4m3fn
            and k_cache_fp8.dtype == torch.float8_e4m3fn
            and v_cache_fp8.dtype == torch.float8_e4m3fn
            and q_scales.dtype == torch.uint8
            and k_chan_scale.dtype == torch.uint8
            and v_chan_scale.dtype == torch.float32
            and block_table.dtype == torch.int32
            and seq_lens.dtype == torch.int32
        ):
            raise ValueError("DecodeDynamicSplitPlan.run: invalid input dtype")

        if not (
            q_fp8.is_contiguous()
            and q_scales.is_contiguous()
            and k_cache_fp8.is_contiguous()
            and k_chan_scale.is_contiguous()
            and v_cache_fp8.is_contiguous()
            and v_chan_scale.is_contiguous()
            and block_table.is_contiguous()
            and seq_lens.is_contiguous()
        ):
            _raise_decode_non_contiguous(
                q_fp8, q_scales, k_cache_fp8, k_chan_scale,
                v_cache_fp8, v_chan_scale, block_table, seq_lens,
            )

        scale_log2 = self._default_scale_log2 if softmax_scale is None else float(softmax_scale) * _LOG2E
        k_shape = k_cache_fp8.shape
        if len(k_shape) != 4:
            raise ValueError(f"DecodeDynamicSplitPlan.run: k_cache_fp8 must be 4D, got {tuple(k_shape)}")
        num_pages, page_size, k_hkv, k_d = int(k_shape[0]), int(k_shape[1]), int(k_shape[2]), int(k_shape[3])
        if page_size <= 0 or (page_size & (_MIN_PAGE_SIZE - 1)) != 0:
            raise NotImplementedError(
                f"page_size={page_size} must be a positive multiple of {_MIN_PAGE_SIZE} (MXFP8 sf_vec_size)."
            )

        out_shape = self._out_shape
        if (
            q_fp8.shape != out_shape
            or k_hkv != self.H_kv
            or k_d != self.D
            or v_cache_fp8.shape != (num_pages, self.D, self.H_kv, page_size)
            or k_chan_scale.shape != (self.H_kv, self.D >> 5)
            or v_chan_scale.shape != (self.H_kv, self.D)
            or q_scales.numel() != self.B * self.H_kv * (self.D >> 5)
            or block_table.shape != (self.B, self.max_blocks)
            or seq_lens.shape != (self.B,)
        ):
            raise ValueError("DecodeDynamicSplitPlan.run: input tensor shapes do not match planned dimensions")

        if out is None:
            o = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
            o_ptr = o.data_ptr()
            needs_copy = False
        else:
            o_ptr = out.data_ptr()
            if (
                out.device == dev
                and out.dtype == torch.bfloat16
                and out.shape == out_shape
                and out.is_contiguous()
                and (o_ptr & 15) == 0
            ):
                o = out
                needs_copy = False
            else:
                o = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
                o_ptr = o.data_ptr()
                needs_copy = True

        if self.B == 0:
            if needs_copy and out is not None:
                out.copy_(o)
                return out
            return o

        if not self._planned:
            self.replan(seq_lens)

        q_ptr = q_fp8.data_ptr()
        if q_ptr & 15:
            q_fp8 = q_fp8.clone()
            q_ptr = q_fp8.data_ptr()

        qs_ptr = q_scales.data_ptr()
        if qs_ptr & 3:
            q_scales = q_scales.clone()
            qs_ptr = q_scales.data_ptr()

        k_ptr = k_cache_fp8.data_ptr()
        if not k_ptr or int(k_shape[0]) == 0:
            k_ptr = q_ptr
        elif (k_ptr & 15) and k_cache_fp8.numel() > 0:
            raise RuntimeError("mxfp8_decode_paged_dyn: k_pool data_ptr must be 16-byte aligned")

        ks_ptr = k_chan_scale.data_ptr()
        if ks_ptr & 3:
            k_chan_scale = k_chan_scale.clone()
            ks_ptr = k_chan_scale.data_ptr()

        v_ptr = v_cache_fp8.data_ptr()
        if not v_ptr or int(v_cache_fp8.size(0)) == 0:
            v_ptr = q_ptr
        elif (v_ptr & 15) and v_cache_fp8.numel() > 0:
            raise RuntimeError("mxfp8_decode_paged_dyn: v_pool data_ptr must be 16-byte aligned")

        vs_ptr = v_chan_scale.data_ptr()
        if vs_ptr & 15:
            v_chan_scale = v_chan_scale.clone()
            vs_ptr = v_chan_scale.data_ptr()

        sl_ptr = seq_lens.data_ptr()
        bt_ptr = block_table.data_ptr() or sl_ptr

        fn = self._dyn_fn
        if fn is None:
            fn = get_kernel(f"mxfp8_decode_paged_dyn_d{self.D}_sm120", 12)
            self._dyn_fn = fn

        dev_idx = self._dev_idx
        stream_handle = _get_raw_stream(dev_idx)
        pdl = int(getattr(self._op, "_pdl", self._pdl))
        if torch.cuda.current_device() != dev_idx:
            with device_guard(dev):
                fn(
                    q_ptr, qs_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr, bt_ptr, sl_ptr,
                    o_ptr, self._mp_ptr, self._lp_ptr, self._op_ptr, self._sc_ptr,
                    self._wt_ptr, self._hdr_ptr,
                    self.B, self.H_q, self.H_kv, self.max_blocks,
                    self.partial_stride, page_size, scale_log2,
                    self.max_ctas, pdl, stream_handle,
                )
        else:
            fn(
                q_ptr, qs_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr, bt_ptr, sl_ptr,
                o_ptr, self._mp_ptr, self._lp_ptr, self._op_ptr, self._sc_ptr,
                self._wt_ptr, self._hdr_ptr,
                self.B, self.H_q, self.H_kv, self.max_blocks,
                self.partial_stride, page_size, scale_log2,
                self.max_ctas, pdl, stream_handle,
            )

        if needs_copy and out is not None:
            out.copy_(o)
            return out
        return o


def plan_decode_dynamic_split(
    *,
    B: int,
    H_q: int,
    H_kv: int,
    D: int,
    max_blocks: int,
    page_size: int = 32,
    max_ctas: Optional[int] = None,
    device: str | torch.device = "cuda",
) -> DecodeDynamicSplitPlan:
    return DecodeDynamicSplitPlan(
        B=B,
        H_q=H_q,
        H_kv=H_kv,
        D=D,
        max_blocks=max_blocks,
        page_size=page_size,
        max_ctas=max_ctas,
        device=device,
    )
