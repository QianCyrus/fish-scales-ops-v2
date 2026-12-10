"""SM120 MXFP8 paged-KV prefill (extend mode) — production Python entrypoint (exact 0.3.0 contract)."""
from __future__ import annotations

import math
from typing import Any, Callable, Optional

import torch

from ..._core.device_ctx import device_guard
from ..._core.loader import get_kernel, has_aot_library
from ..._ops.attention import get_paged_prefill_op
from ..._ops.attention.base import _LOG2E
from ..._ops.attention.sm120 import _get_raw_stream
from . import _require_sm120

FP8_E4M3_MAX = 448.0
_SUPPORTED_D = (32, 64, 128, 256)
_MIN_PAGE_SIZE = 32
_KBR = 64

_WORK_UNITS_CACHE: dict[tuple[int, int, tuple[int, ...], int], tuple[torch.Tensor, int]] = {}


def _build_work_units(qo_indptr_cpu: torch.Tensor, num_q_heads: int, device: torch.device) -> tuple[torch.Tensor, int]:
    indptr_list = qo_indptr_cpu.tolist()
    B = len(indptr_list) - 1
    if B <= 0:
        return torch.empty(0, dtype=torch.int32, device=device), 0

    cache_key = None
    if device.type == "cuda" and torch.cuda.is_available():
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        stream_handle = _get_raw_stream(dev_idx)
        if torch.cuda.current_device() != dev_idx:
            with device_guard(device):
                capturing = torch.cuda.is_current_stream_capturing()
        else:
            capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            cache_key = (dev_idx, stream_handle, tuple(indptr_list), int(num_q_heads))
            cached = _WORK_UNITS_CACHE.get(cache_key)
            if cached is not None:
                return cached

    flat: list[int] = []
    ext = flat.extend
    for b in range(B):
        q_len = int(indptr_list[b + 1]) - int(indptr_list[b])
        n_tiles_b = (q_len + _KBR - 1) >> 6
        if n_tiles_b > 0:
            for h in range(num_q_heads):
                for qt in range(n_tiles_b):
                    ext((b, h, qt))
    N = len(flat) // 3
    if N == 0:
        res = (torch.empty(0, dtype=torch.int32, device=device), 0)
    else:
        res = (torch.tensor(flat, dtype=torch.int32, device=device), N)

    if cache_key is not None:
        if len(_WORK_UNITS_CACHE) >= 64:
            _WORK_UNITS_CACHE.clear()
        _WORK_UNITS_CACHE[cache_key] = res
    return res


def _raise_prefill_non_contiguous(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_pool_fp8: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_pool_fp8: torch.Tensor,
    v_chan_scale: torch.Tensor,
    qo_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
) -> None:
    for _name, _t in (
        ("q_fp8", q_fp8), ("q_scales", q_scales),
        ("k_pool_fp8", k_pool_fp8), ("k_chan_scale", k_chan_scale),
        ("v_pool_fp8", v_pool_fp8), ("v_chan_scale", v_chan_scale),
        ("qo_indptr", qo_indptr), ("paged_kv_indices", paged_kv_indices),
        ("paged_kv_indptr", paged_kv_indptr), ("paged_kv_last_page_len", paged_kv_last_page_len),
    ):
        if not _t.is_contiguous():
            raise ValueError(
                f"PrefillPagedPlan.run: {_name} must be contiguous; "
                f"call .contiguous() before run() or use mxfp8_paged_prefill_fwd"
            )


def mxfp8_paged_prefill_fwd(
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    k_pool_fp8: torch.Tensor,
    k_chan_scale: torch.Tensor,
    v_pool_fp8: torch.Tensor,
    v_chan_scale: torch.Tensor,
    qo_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    *,
    softmax_scale: Optional[float] = None,
    causal: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Paged-KV ragged SM120 MXFP8 prefill/extend forward.

    Causal masking uses bottom-right KV-extend alignment
    (``k_pos <= q_pos + (kv_len - q_len)``), matching FlashInfer and
    fish-scales-ops 0.3.0 ``mxfp8_paged_prefill_fwd``.
    """
    _require_sm120("mxfp8_paged_prefill_fwd", q_fp8)
    if not (q_fp8.is_cuda and k_pool_fp8.is_cuda and v_pool_fp8.is_cuda):
        raise RuntimeError("q / k_pool / v_pool must be CUDA")
    op = get_paged_prefill_op(q_fp8.device)
    dev, total_q, H_q, D, H_kv, page_size = op.validate_inputs(
        q_fp8,
        q_scales,
        k_pool_fp8,
        k_chan_scale,
        v_pool_fp8,
        v_chan_scale,
        qo_indptr,
        paged_kv_indices,
        paged_kv_indptr,
        paged_kv_last_page_len,
    )
    if D not in _SUPPORTED_D:
        raise NotImplementedError(f"head_dim must be in {_SUPPORTED_D}; got D={D}")
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D)

    work_units, total_work = _build_work_units(qo_indptr.detach().cpu(), int(H_q), dev)
    return op.run_validated(
        q_fp8,
        q_scales,
        k_pool_fp8,
        k_chan_scale,
        v_pool_fp8,
        v_chan_scale,
        qo_indptr,
        paged_kv_indices,
        paged_kv_indptr,
        paged_kv_last_page_len,
        work_units,
        int(total_work),
        bool(causal),
        float(softmax_scale),
        dev=dev,
        total_q=total_q,
        H_q=H_q,
        D=D,
        H_kv=H_kv,
        page_size=page_size,
        pre_contig=False,
        out=out,
    )


class PrefillPagedPlan:
    def __init__(
        self,
        *,
        qo_indptr_cpu: torch.Tensor,
        num_q_heads: int,
        device: str | torch.device = "cuda",
    ):
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        _require_sm120("PrefillPagedPlan", dev)
        if qo_indptr_cpu.device.type != "cpu":
            raise ValueError("qo_indptr_cpu must be a CPU int32 tensor for planning")
        if qo_indptr_cpu.dtype != torch.int32:
            raise ValueError("qo_indptr_cpu must be int32")
        self.num_q_heads = int(num_q_heads)
        self.device = dev
        self._dev_idx = int(dev.index) if dev.index is not None else 0
        self._op = get_paged_prefill_op(dev)
        self._pdl = int(getattr(self._op, "_pdl", 1))
        self._sm_count = int(self._op.sm_count)
        self.work_units, self.total_work = _build_work_units(qo_indptr_cpu, self.num_q_heads, self.device)
        self._wu_flat = self.work_units.view(-1)
        self._wu_ptr = int(self._wu_flat.data_ptr())
        self._grid_x = min(int(self.total_work), self._sm_count * 2)
        self._total_q = int(qo_indptr_cpu[-1].item()) if qo_indptr_cpu.numel() > 0 else 0
        self._default_scale_log2 = {d: float((1.0 / math.sqrt(d)) * _LOG2E) for d in _SUPPORTED_D}
        self._out_shapes = {d: (self._total_q, self.num_q_heads, d) for d in _SUPPORTED_D}
        self._fns: dict[int, Callable[..., Any]] = (
            {d: get_kernel(f"mxfp8_attn_paged_d{d}_sm120", 12) for d in _SUPPORTED_D}
            if has_aot_library(12)
            else {}
        )
        self._fn: Optional[Callable[..., Any]] = self._fns.get(128)

    def run(
        self,
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        k_pool_fp8: torch.Tensor,
        k_chan_scale: torch.Tensor,
        v_pool_fp8: torch.Tensor,
        v_chan_scale: torch.Tensor,
        qo_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        *,
        softmax_scale: Optional[float] = None,
        causal: bool = True,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dev = self.device
        if not (
            q_fp8.device == dev
            and q_scales.device == dev
            and k_pool_fp8.device == dev
            and k_chan_scale.device == dev
            and v_pool_fp8.device == dev
            and v_chan_scale.device == dev
            and qo_indptr.device == dev
            and paged_kv_indices.device == dev
            and paged_kv_indptr.device == dev
            and paged_kv_last_page_len.device == dev
        ):
            raise RuntimeError(f"PrefillPagedPlan.run: all input tensors must be on {dev}")

        if not (
            q_fp8.dtype == torch.float8_e4m3fn
            and k_pool_fp8.dtype == torch.float8_e4m3fn
            and v_pool_fp8.dtype == torch.float8_e4m3fn
            and q_scales.dtype == torch.uint8
            and k_chan_scale.dtype == torch.uint8
            and v_chan_scale.dtype == torch.float32
            and qo_indptr.dtype == torch.int32
            and paged_kv_indices.dtype == torch.int32
            and paged_kv_indptr.dtype == torch.int32
            and paged_kv_last_page_len.dtype == torch.int32
        ):
            raise ValueError("PrefillPagedPlan.run: invalid input dtype")

        if not (
            q_fp8.is_contiguous()
            and q_scales.is_contiguous()
            and k_pool_fp8.is_contiguous()
            and k_chan_scale.is_contiguous()
            and v_pool_fp8.is_contiguous()
            and v_chan_scale.is_contiguous()
            and qo_indptr.is_contiguous()
            and paged_kv_indices.is_contiguous()
            and paged_kv_indptr.is_contiguous()
            and paged_kv_last_page_len.is_contiguous()
        ):
            _raise_prefill_non_contiguous(
                q_fp8, q_scales, k_pool_fp8, k_chan_scale,
                v_pool_fp8, v_chan_scale, qo_indptr,
                paged_kv_indices, paged_kv_indptr, paged_kv_last_page_len,
            )

        q_shape = q_fp8.shape
        if len(q_shape) != 3:
            raise RuntimeError("q must be 3D [total_q, H_q, D]")
        total_q, H_q, D = int(q_shape[0]), int(q_shape[1]), int(q_shape[2])

        default_scale = self._default_scale_log2.get(D)
        if default_scale is None:
            raise NotImplementedError(f"mxfp8_attn_fwd_paged launch failed: unsupported head_dim={D}")
        scale_log2 = default_scale if softmax_scale is None else float(softmax_scale) * _LOG2E

        k_shape = k_pool_fp8.shape
        if len(k_shape) != 4:
            raise RuntimeError("k_pool must be 4D [num_pages, page_size, H_kv, D]")
        num_pages, page_size, H_kv, k_d = int(k_shape[0]), int(k_shape[1]), int(k_shape[2]), int(k_shape[3])
        if page_size <= 0 or (page_size & (_MIN_PAGE_SIZE - 1)) != 0:
            raise NotImplementedError(
                f"page_size={page_size} must be a positive multiple of {_MIN_PAGE_SIZE} (MXFP8 sf_vec_size)."
            )
        B_ind = int(paged_kv_last_page_len.numel())
        if (
            total_q != self._total_q
            or H_q != self.num_q_heads
            or k_d != D
            or H_kv <= 0
            or H_q % H_kv != 0
            or v_pool_fp8.shape != (num_pages, D, H_kv, page_size)
            or k_chan_scale.shape != (H_kv, D >> 5)
            or v_chan_scale.shape != (H_kv, D)
            or q_scales.numel() != ((total_q + 15) >> 4) * H_q * (D >> 5)
            or qo_indptr.shape != (B_ind + 1,)
            or paged_kv_indptr.shape != (B_ind + 1,)
        ):
            raise ValueError("PrefillPagedPlan.run: input tensor shapes do not match planned dimensions")

        tw = int(self.total_work)
        if tw <= 0 or total_q == 0:
            return out if out is not None else torch.empty((total_q, H_q, D), dtype=torch.bfloat16, device=dev)

        out_shape = (
            self._out_shapes[D]
            if (total_q == self._total_q and H_q == self.num_q_heads)
            else (total_q, H_q, D)
        )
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

        q_ptr = q_fp8.data_ptr()
        if q_ptr & 15:
            q_fp8 = q_fp8.clone()
            q_ptr = q_fp8.data_ptr()

        qs_ptr = q_scales.data_ptr()
        if qs_ptr & 3:
            q_scales = q_scales.clone()
            qs_ptr = q_scales.data_ptr()

        k_ptr = k_pool_fp8.data_ptr()
        if not k_ptr or num_pages == 0:
            k_ptr = q_ptr
            num_pages = 1
        elif (k_ptr & 15) and k_pool_fp8.numel() > 0:
            raise RuntimeError("mxfp8_attn_fwd_paged: k_pool data_ptr must be 16-byte aligned")

        ks_ptr = k_chan_scale.data_ptr()
        if ks_ptr & 3:
            k_chan_scale = k_chan_scale.clone()
            ks_ptr = k_chan_scale.data_ptr()

        v_ptr = v_pool_fp8.data_ptr()
        if not v_ptr or int(v_pool_fp8.size(0)) == 0:
            v_ptr = q_ptr
        elif (v_ptr & 15) and v_pool_fp8.numel() > 0:
            raise RuntimeError("mxfp8_attn_fwd_paged: v_pool data_ptr must be 16-byte aligned")

        vs_ptr = v_chan_scale.data_ptr()
        if vs_ptr & 15:
            v_chan_scale = v_chan_scale.clone()
            vs_ptr = v_chan_scale.data_ptr()

        qo_ptr = qo_indptr.data_ptr()
        kv_idx_ptr = paged_kv_indices.data_ptr() or qo_ptr
        kv_ind_ptr = paged_kv_indptr.data_ptr()
        kv_last_ptr = paged_kv_last_page_len.data_ptr()
        wu_ptr = self._wu_ptr or qo_ptr

        fn = self._fns.get(D)
        if fn is None:
            fn = get_kernel(f"mxfp8_attn_paged_d{D}_sm120", 12)
            self._fns[D] = fn
            if D == 128:
                self._fn = fn

        dev_idx = self._dev_idx
        stream_handle = _get_raw_stream(dev_idx)
        causal_i = 1 if causal else 0
        pdl = int(getattr(self._op, "_pdl", self._pdl))
        if torch.cuda.current_device() != dev_idx:
            with device_guard(dev):
                fn(
                    q_ptr, qs_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr,
                    qo_ptr, kv_idx_ptr, kv_ind_ptr, kv_last_ptr, wu_ptr, o_ptr,
                    num_pages, tw, H_q, H_kv, page_size, causal_i,
                    scale_log2, self._grid_x, pdl, stream_handle,
                )
        else:
            fn(
                q_ptr, qs_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr,
                qo_ptr, kv_idx_ptr, kv_ind_ptr, kv_last_ptr, wu_ptr, o_ptr,
                num_pages, tw, H_q, H_kv, page_size, causal_i,
                scale_log2, self._grid_x, pdl, stream_handle,
            )

        if needs_copy and out is not None:
            out.copy_(o)
            return out
        return o


def plan_paged_prefill(
    *,
    qo_indptr_cpu: torch.Tensor,
    num_q_heads: int,
    device: str | torch.device = "cuda",
) -> PrefillPagedPlan:
    return PrefillPagedPlan(qo_indptr_cpu=qo_indptr_cpu, num_q_heads=num_q_heads, device=device)


def _ue8m0_pack(log2_scale: torch.Tensor) -> torch.Tensor:
    e = log2_scale.clamp(-127, 127).round().to(torch.int32)
    return (e + 127).to(torch.uint8)


def quantize_q_ragged(q_bf16: torch.Tensor, n_q_heads: int, block: int = 32):
    if q_bf16.dim() != 3:
        raise ValueError(f"quantize_q_ragged expects 3D [total_q, H_q, D], got {tuple(q_bf16.shape)}")
    total_q, H_q, D = q_bf16.shape
    if H_q != n_q_heads:
        raise ValueError(f"H_q={H_q} != n_q_heads={n_q_heads}")
    if block <= 0 or D % block != 0:
        raise ValueError(f"D={D} must be a multiple of block={block}")
    n_kblk = D // block
    n_q_tile = (total_q + 15) // 16

    pad = n_q_tile * 16 - total_q
    if pad > 0:
        q_pad = torch.zeros(pad, H_q, D, dtype=q_bf16.dtype, device=q_bf16.device)
        q_full = torch.cat([q_bf16, q_pad], dim=0)
    else:
        q_full = q_bf16

    q5 = q_full.float().reshape(n_q_tile, 16, H_q, n_kblk, block)
    amax = q5.abs().amax(dim=(1, 4)).clamp_min(1e-30)
    log2_s = torch.ceil(torch.log2(amax / FP8_E4M3_MAX))
    sb = _ue8m0_pack(log2_s)
    sf = torch.pow(2.0, log2_s.to(torch.float32))
    sc = sf.unsqueeze(1).unsqueeze(-1)
    qf = (q5 / sc).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).reshape(n_q_tile * 16, H_q, D)
    if pad > 0:
        qf = qf[:total_q].contiguous()
    return qf, sb
