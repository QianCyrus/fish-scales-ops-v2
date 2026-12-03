"""SM120 MXFP8 paged-KV decode forward — production Python entrypoint (exact 0.3.0 contract)."""
from __future__ import annotations

import math
import os
from typing import Optional

import torch

from ..._core.device_ctx import current_device_ctx
from ..._core.loader import get_tuning_table
from ..._core.routing import resolve_force_and_bi
from ..._ops.attention import get_decode_op
from . import _require_sm120

FP8_E4M3_MAX = 448.0
_SUPPORTED_D = (32, 64, 128, 256)
_KERNEL_BC = 32
_MIN_PAGE_SIZE = 32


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
) -> int:
    if isinstance(device, str):
        device = torch.device(device)
    ctx = current_device_ctx(device)
    arch_major = ctx.sm_major if ctx.sm_major in (9, 10, 12) else 12
    attn_cfg = get_tuning_table(arch_major)["families"]["attention"]
    env_split = -1
    raw_split = os.environ.get("FSO_ATTN_DECODE_SPLIT")
    if raw_split:
        try:
            v = int(raw_split)
            if v >= 1:
                env_split = v
        except ValueError:
            pass
    bi, force = resolve_force_and_bi(attn_cfg, force_override=env_split, arch_major=ctx.sm_major)
    if bi != 0:
        return 1
    if force >= 1:
        return int(force)
    work_units = max(B * H_kv, 1)
    sm_count = max(1, ctx.sm_count)
    # When work_units already covers >= 75% of SMs (each CTA has 2 cooperative warps),
    # skip split-K reduction overhead completely (e.g., D=128 B=16 H_kv=8 -> 128 WUs -> 1555+ GB/s).
    if work_units * 4 >= sm_count * 3:
        return 1
    target_waves = max(1, int(attn_cfg["decode_split_target_waves"]))
    target = max(target_waves * sm_count // work_units, 1)
    # Balance KV scan work (~max_blocks / s) against single-SM L2 reduction (~s * D):
    # optimal s* = sqrt(c * max_blocks), capped to avoid L2 reduction dominance or empty splits.
    is_d256 = (D == 256)
    s_cap = 32 if is_d256 else 64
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
    return s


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

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D)
    if kv_split_k is None:
        kv_split_k = _auto_kv_split(
            B, H_kv, device=dev, max_blocks=max_blocks, D=D,
        )
    ns = int(kv_split_k)
    if ns < 1:
        raise RuntimeError("num_splits must be >= 1")

    if ns > 1:
        m_partial = torch.empty(B, H_q, ns, dtype=torch.float32, device=dev)
        l_partial = torch.empty(B, H_q, ns, dtype=torch.float32, device=dev)
        o_partial = torch.empty(B, H_q, ns, D, dtype=torch.float32, device=dev)
        sync_counter = torch.zeros(B, H_q, dtype=torch.int32, device=dev)
        target_counter = ns
    else:
        m_partial = l_partial = o_partial = sync_counter = None
        target_counter = 1

    return op.run_fast(
        q_fp8,
        q_scales,
        k_cache_fp8,
        k_chan_scale,
        v_cache_fp8,
        v_chan_scale,
        block_table,
        seq_lens,
        m_partial,
        l_partial,
        o_partial,
        sync_counter,
        ns,
        target_counter,
        float(softmax_scale),
        B=B,
        H_q=H_q,
        H_kv=H_kv,
        D=D,
        max_blocks=max_blocks,
        page_size=page_size,
        gqa_group=gqa_group,
        dev=dev,
        pre_contig=False,
        out=out,
    )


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
        assert H_q % H_kv == 0
        gqa_group = H_q // H_kv
        if gqa_group > 64:
            raise NotImplementedError(f"gqa_group={gqa_group} > 64 exceeds kernel M-row capacity (kBr=64)")
        if kv_split_k is None:
            kv_split_k = _auto_kv_split(B, H_kv, device=dev, max_blocks=max_blocks, D=D)

        self.B = B
        self.H_q = H_q
        self.H_kv = H_kv
        self.D = D
        self.max_blocks = max_blocks
        self.kv_split_k = kv_split_k
        self._captured = False
        self._device = dev
        self._gqa_group = gqa_group
        self._op = get_decode_op(dev)

        if kv_split_k > 1:
            self._m_partial = torch.empty(B, H_q, kv_split_k, dtype=torch.float32, device=dev)
            self._l_partial = torch.empty(B, H_q, kv_split_k, dtype=torch.float32, device=dev)
            self._o_partial = torch.empty(B, H_q, kv_split_k, D, dtype=torch.float32, device=dev)
            self._sync_counter = torch.zeros(B, H_q, dtype=torch.int32, device=dev)
            self._expected_counter = 0
        else:
            self._m_partial = torch.empty(0, dtype=torch.float32, device=dev)
            self._l_partial = torch.empty(0, dtype=torch.float32, device=dev)
            self._o_partial = torch.empty(0, dtype=torch.float32, device=dev)
            self._sync_counter = torch.empty(0, dtype=torch.int32, device=dev)
            self._expected_counter = 0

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
        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(self.D)
        if q_fp8.device != self._device:
            raise RuntimeError(f"DecodePagedPlan.run: q_fp8 must be on {self._device}, got {q_fp8.device}")

        for _name, _t in (
            ("q_fp8", q_fp8), ("q_scales", q_scales),
            ("k_cache_fp8", k_cache_fp8), ("k_chan_scale", k_chan_scale),
            ("v_cache_fp8", v_cache_fp8), ("v_chan_scale", v_chan_scale),
            ("block_table", block_table), ("seq_lens", seq_lens),
        ):
            assert _t.is_contiguous(), (
                f"DecodePagedPlan.run: {_name} must be contiguous; "
                f"call .contiguous() before run() or use mxfp8_decode_paged_fwd"
            )

        if self.kv_split_k > 1:
            # Negative target_counter enables in-kernel self-reset of _sync_counter[bhq] = 0
            # by the winning split CTA, eliminating per-call zero_() kernels in eager & CUDA graphs.
            target_counter = -int(self.kv_split_k)
        else:
            target_counter = 1

        return self._op.run_fast(
            q_fp8,
            q_scales,
            k_cache_fp8,
            k_chan_scale,
            v_cache_fp8,
            v_chan_scale,
            block_table,
            seq_lens,
            self._m_partial,
            self._l_partial,
            self._o_partial,
            self._sync_counter,
            int(self.kv_split_k),
            int(target_counter),
            float(softmax_scale),
            B=self.B,
            H_q=self.H_q,
            H_kv=self.H_kv,
            D=self.D,
            max_blocks=self.max_blocks,
            gqa_group=self._gqa_group,
            dev=self._device,
            pre_contig=True,
            out=out,
        )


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
    B, H_q, D = q_bf16.shape
    assert H_q % n_kv_heads == 0
    gqa = H_q // n_kv_heads
    n_kblk = D // block
    q3 = q_bf16.float().reshape(B, n_kv_heads, gqa, n_kblk, block)
    amax = q3.abs().amax(dim=(2, 4)).clamp_min(1e-30)
    log2_s = torch.ceil(torch.log2(amax / FP8_E4M3_MAX))
    sb = _ue8m0_pack(log2_s)
    sf = torch.pow(torch.tensor(2.0, device=q_bf16.device), log2_s.to(torch.float32))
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
    B, S, H_kv, D = k_bf16.shape
    assert v_bf16.shape == (B, S, H_kv, D)
    assert S % page_size == 0, f"S={S} must be a multiple of page_size={page_size}"
    n_pages = S // page_size

    if k_chan_scale is None:
        k_chan_scale = compute_k_chan_scale(k_bf16, block=block)
    if v_chan_scale is None:
        v_chan_scale = compute_v_chan_scale(v_bf16)

    log2_k = k_chan_scale.to(torch.int32) - 127
    sfk = torch.pow(torch.tensor(2.0, device=k_bf16.device), log2_k.to(torch.float32))
    scale_k = sfk.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
    Kq = (k_bf16.float().reshape(B, S, H_kv, D // block, block) / scale_k).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    K_cache = Kq.reshape(B, n_pages, page_size, H_kv, D)

    V_f32 = v_bf16.float()
    Vq = (V_f32 / v_chan_scale.unsqueeze(0).unsqueeze(0)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    V_cache = Vq.reshape(B, n_pages, page_size, H_kv, D).permute(0, 1, 4, 3, 2).contiguous()
    return K_cache, k_chan_scale, V_cache, v_chan_scale
