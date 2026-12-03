"""SM120 MXFP8 paged-KV prefill (extend mode) — production Python entrypoint (exact 0.3.0 contract)."""
from __future__ import annotations

import math
from typing import Optional

import torch

from ..._ops.attention import get_paged_prefill_op
from . import _require_sm120

FP8_E4M3_MAX = 448.0
_SUPPORTED_D = (32, 64, 128, 256)
_MIN_PAGE_SIZE = 32
_KBR = 64


def _build_work_units(qo_indptr_cpu: torch.Tensor, num_q_heads: int, device: torch.device) -> tuple[torch.Tensor, int]:
    B = qo_indptr_cpu.numel() - 1
    q_lens = (qo_indptr_cpu[1:] - qo_indptr_cpu[:-1]).tolist()
    rows = []
    for b in range(B):
        n_tiles_b = (q_lens[b] + _KBR - 1) // _KBR
        for h in range(num_q_heads):
            for qt in range(n_tiles_b):
                rows.append((b, h, qt))
    N = len(rows)
    if N == 0:
        return torch.empty(0, dtype=torch.int32, device=device), 0
    flat = torch.tensor(rows, dtype=torch.int32, device=device).reshape(-1)
    return flat.contiguous(), N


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
        self._op = get_paged_prefill_op(dev)
        self.work_units, self.total_work = _build_work_units(qo_indptr_cpu, self.num_q_heads, self.device)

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
        for _name, _t in (
            ("q_fp8", q_fp8), ("q_scales", q_scales),
            ("k_pool_fp8", k_pool_fp8), ("k_chan_scale", k_chan_scale),
            ("v_pool_fp8", v_pool_fp8), ("v_chan_scale", v_chan_scale),
            ("qo_indptr", qo_indptr), ("paged_kv_indices", paged_kv_indices),
            ("paged_kv_indptr", paged_kv_indptr), ("paged_kv_last_page_len", paged_kv_last_page_len),
        ):
            assert _t.is_contiguous(), (
                f"PrefillPagedPlan.run: {_name} must be contiguous; "
                f"call .contiguous() before run() or use mxfp8_paged_prefill_fwd"
            )
        if softmax_scale is None:
            if q_fp8.dim() != 3:
                raise RuntimeError("q must be 3D [total_q, H_q, D]")
            softmax_scale = 1.0 / math.sqrt(int(q_fp8.size(2)))
        return self._op(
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
            self.work_units,
            int(self.total_work),
            bool(causal),
            float(softmax_scale),
            pre_contig=True,
            out=out,
        )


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
    total_q, H_q, D = q_bf16.shape
    assert H_q == n_q_heads, f"H_q={H_q} != n_q_heads={n_q_heads}"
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
    sf = torch.pow(torch.tensor(2.0, device=q_bf16.device), log2_s.to(torch.float32))
    sc = sf.unsqueeze(1).unsqueeze(-1)
    qf = (q5 / sc).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).reshape(n_q_tile * 16, H_q, D)
    if pad > 0:
        qf = qf[:total_q].contiguous()
    return qf, sb
