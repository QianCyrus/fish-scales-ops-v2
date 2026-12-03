"""SM120 MXFP8 paged-KV decode forward — production Python entrypoint (exact 0.3.0 contract)."""
from __future__ import annotations

import math
import os
from typing import Optional

import torch

from ..._core.device_ctx import current_device_ctx
from ..._core.loader import get_tuning_table
from ..._core.routing import resolve_force_and_bi
from . import _require_sm120

FP8_E4M3_MAX = 448.0
_SUPPORTED_D = (32, 64, 128, 256)
_KERNEL_BC = 32
_MIN_PAGE_SIZE = 32


def _sm_count(device=None) -> int:
    return max(1, current_device_ctx(device).sm_count)


def _auto_kv_split(
    B: int,
    H_kv: int,
    device=None,
    *,
    max_blocks: Optional[int] = None,
    D: Optional[int] = None,
) -> int:
    ctx = current_device_ctx(device)
    attn_cfg = get_tuning_table()["families"]["attention"]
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


def _check_inputs(q_fp8, q_scales, k_cache, k_chan_scale, v_cache, v_chan_scale, block_table, seq_lens):
    assert q_fp8.dtype == torch.float8_e4m3fn, "q_fp8 must be float8_e4m3fn"
    assert k_cache.dtype == torch.float8_e4m3fn, "k_cache must be float8_e4m3fn"
    assert v_cache.dtype == torch.float8_e4m3fn, "v_cache must be float8_e4m3fn"
    assert q_scales.dtype == torch.uint8 and k_chan_scale.dtype == torch.uint8
    assert v_chan_scale.dtype == torch.float32, "v_chan_scale must be fp32 [H_kv, D]"
    assert block_table.dtype == torch.int32, "block_table must be int32"
    assert seq_lens.dtype == torch.int32, "seq_lens must be int32"

    B, H_q, D = q_fp8.shape
    if D not in _SUPPORTED_D:
        raise NotImplementedError(f"head_dim must be in {_SUPPORTED_D}; got D={D}")

    assert k_cache.dim() == 4, "K cache must be 4D [num_pages, page_size, H_kv, D]"
    num_pages, page_size, H_kv, D_k = k_cache.shape
    if page_size < _MIN_PAGE_SIZE or page_size % _MIN_PAGE_SIZE != 0:
        raise NotImplementedError(
            f"page_size={page_size} must be a positive multiple of {_MIN_PAGE_SIZE} (MXFP8 sf_vec_size)."
        )
    assert D_k == D, "K cache head_dim must match Q"
    assert v_cache.shape == (num_pages, D, H_kv, page_size), (
        f"V cache must be [num_pages, D, H_kv, page_size], got {tuple(v_cache.shape)}"
    )
    assert H_q % H_kv == 0, f"H_q={H_q} must be a multiple of H_kv={H_kv}"
    gqa_group = H_q // H_kv
    if gqa_group > 64:
        raise NotImplementedError(f"gqa_group={gqa_group} > 64 exceeds kernel M-row capacity (kBr=64)")

    assert q_scales.shape == (B, H_kv, D // 32)
    assert k_chan_scale.shape == (H_kv, D // 32)
    assert v_chan_scale.shape == (H_kv, D), f"v_chan_scale must be [{H_kv}, {D}]; got {tuple(v_chan_scale.shape)}"
    assert block_table.dim() == 2 and block_table.size(0) == B
    assert seq_lens.shape == (B,)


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
    _require_sm120("mxfp8_decode_paged_fwd")
    _check_inputs(q_fp8, q_scales, k_cache_fp8, k_chan_scale, v_cache_fp8, v_chan_scale, block_table, seq_lens)
    B, H_q, D = q_fp8.shape
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D)
    if kv_split_k is None:
        kv_split_k = _auto_kv_split(
            B, k_cache_fp8.size(2), device=q_fp8.device,
            max_blocks=int(block_table.size(1)), D=D,
        )
    assert kv_split_k >= 1

    dev = q_fp8.device
    if kv_split_k > 1:
        m_partial = torch.empty(B, H_q, kv_split_k, dtype=torch.float32, device=dev)
        l_partial = torch.empty(B, H_q, kv_split_k, dtype=torch.float32, device=dev)
        o_partial = torch.empty(B, H_q, kv_split_k, D, dtype=torch.float32, device=dev)
        sync_counter = torch.zeros(B, H_q, dtype=torch.int32, device=dev)
        target_counter = kv_split_k
    else:
        m_partial = torch.empty(0, dtype=torch.float32, device=dev)
        l_partial = torch.empty(0, dtype=torch.float32, device=dev)
        o_partial = torch.empty(0, dtype=torch.float32, device=dev)
        sync_counter = torch.empty(0, dtype=torch.int32, device=dev)
        target_counter = 1

    out_real = torch.ops.fish_scales_ops.mxfp8_decode_paged(
        q_fp8.contiguous(), q_scales.contiguous(),
        k_cache_fp8.contiguous(), k_chan_scale.contiguous(),
        v_cache_fp8.contiguous(), v_chan_scale.contiguous(),
        block_table.contiguous(), seq_lens.contiguous(),
        m_partial, l_partial, o_partial, sync_counter,
        int(kv_split_k), int(target_counter), float(softmax_scale),
    )
    if out is None:
        return out_real
    out.copy_(out_real)
    return out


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
        _require_sm120("DecodePagedPlan")
        if D not in _SUPPORTED_D:
            raise NotImplementedError(f"head_dim must be in {_SUPPORTED_D}; got D={D}")
        assert H_q % H_kv == 0
        gqa_group = H_q // H_kv
        if gqa_group > 64:
            raise NotImplementedError(f"gqa_group={gqa_group} > 64 exceeds kernel M-row capacity (kBr=64)")
        dev = torch.device(device)
        if kv_split_k is None:
            kv_split_k = _auto_kv_split(B, H_kv, device=dev, max_blocks=max_blocks, D=D)

        self.B = B
        self.H_q = H_q
        self.H_kv = H_kv
        self.D = D
        self.max_blocks = max_blocks
        self.kv_split_k = kv_split_k
        self._captured = False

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

        out_real = torch.ops.fish_scales_ops.mxfp8_decode_paged(
            q_fp8, q_scales, k_cache_fp8, k_chan_scale, v_cache_fp8, v_chan_scale,
            block_table, seq_lens,
            self._m_partial, self._l_partial, self._o_partial, self._sync_counter,
            int(self.kv_split_k), int(target_counter), float(softmax_scale),
        )
        if out is None:
            return out_real
        out.copy_(out_real)
        return out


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
