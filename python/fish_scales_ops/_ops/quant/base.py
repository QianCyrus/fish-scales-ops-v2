"""Narrow QuantBase contract and universal validation/allocation/1x128/128x128 helpers.

Strict dependency rule: `base.py` NEVER imports per-arch subclasses (`sm90`, `sm100`, `sm120`).
Architecture-specific capabilities (`MXFP8QuantCapable`, `HopperQuantCapable`) live in
`_ops/quant/capabilities.py`, and dispatch registration lives once in `_ops/quant/registry.py`.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from ..._core.device_ctx import ArchDispatcher, DeviceContext, device_guard
from ..._core.loader import get_kernel, get_tuning_table
from ..._core.routing import quant_pdl_flag
from .._align import require_bf16_vector_aligned, require_out_aligned


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def check_cuda_bf16(t: torch.Tensor, name: str, require_contig: bool = True) -> None:
    if not t.is_cuda:
        raise RuntimeError(f"{name} must be on CUDA")
    if t.dtype != torch.bfloat16:
        raise RuntimeError(f"{name} must be bf16")
    if require_contig and not t.is_contiguous():
        raise RuntimeError(f"{name} must be contiguous")


def check_scales_are_ue8m0(s_f32: torch.Tensor, what: str) -> None:
    with device_guard(s_f32.device):
        if torch.cuda.is_current_stream_capturing():
            # Never perform a host sync (.item()) during CUDA Graph capture.
            return
        mant = torch.bitwise_and(s_f32.contiguous().view(torch.int32), 0x7FFFFF)
        if bool((mant != 0).any().item()):
            raise RuntimeError(
                f"{what} must be UE8M0-exact (powers of two): quantize with use_ue8m0=True (sm_120 default). "
                "A non-power-of-two FP32 scale would be truncated to its exponent and the block dequantised "
                "0.5-1.0x too small."
            )


def _leading_rows(x: torch.Tensor) -> int:
    return int(x.size(0)) if x.dim() == 2 else math.prod(int(d) for d in x.shape[:-1])


def require_contiguous_scale_2d(t: torch.Tensor, op_name: str, arg_name: str) -> None:
    if t.numel() > 0 and not t.is_contiguous():
        raise ValueError(
            f"{op_name}: {arg_name} with shape {list(t.shape)} and strides {tuple(t.stride())} is not contiguous; "
            "calling .contiguous() on a transposed or sliced scale tensor would corrupt the block-scale layout"
        )


def fast_grid(total_warps: int, flat_cap: int, stride_cap: int) -> int:
    ctas = (total_warps + 7) >> 3
    if ctas < 1:
        return 1
    if ctas <= flat_cap:
        return ctas
    return stride_cap if ctas > stride_cap else ctas


class QuantBase:
    """Narrow shared base for universal quantization ops across sm_90 / sm_100 / sm_120.

    Holds device context, grid/PDL parameters, and the universal 1x128 / 128x128 /
    sorted-gather ops supported across all architectures. Blackwell MXFP8 ops live in
    `BlackwellMXFP8QuantMixin` and Hopper-only ops live on `QuantSM90`.
    """

    _CTAS_PER_SM: int = 6
    _ARCH_SUFFIX: str = ""
    _DISPATCHER: Optional[ArchDispatcher] = None

    def __init__(self, ctx: DeviceContext) -> None:
        self.ctx = ctx
        self.sm_major = ctx.sm_major
        self.sm_count = max(1, ctx.sm_count)
        q_cfg = get_tuning_table(ctx.sm_major)["families"]["quant"]
        wave = self.sm_count * self._CTAS_PER_SM
        self.flat_cap = wave * int(q_cfg["flat_max_waves"])
        self.stride_cap = wave * int(q_cfg["stride_waves"])

    @property
    def pdl(self) -> int:
        return quant_pdl_flag(self.sm_major)

    @classmethod
    def for_device(cls, device: torch.device, op: str) -> "QuantBase":
        dispatcher = cls._DISPATCHER
        if dispatcher is None:
            raise RuntimeError(
                f"{op}: QuantBase._DISPATCHER is not initialized; import fish_scales_ops._ops.quant.registry first"
            )
        return dispatcher.get(device, op_name=op)

    # ------------------------------------------------------------------
    # Universal Dense BSFP8 1x128 / 128x128 & Sorted-Gather Fallback
    # ------------------------------------------------------------------

    def quantize_1x128(self, x: torch.Tensor, use_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        dev = x.device
        K = int(x.size(-1))
        M = _leading_rows(x)
        x2 = x.view(M, K)
        k512 = (K & 511) == 0

        # Match 0.3.0 alignment contract: 16B for fp32 lanes when 16B aligned, 8B for K%512==0, 4B otherwise.
        vec_bytes = 8 if k512 else 4
        if M > 0 and K > 0 and ((x2.data_ptr() & (vec_bytes - 1)) or (M > 1 and ((K << 1) & (vec_bytes - 1)))):
            require_bf16_vector_aligned(x2, M, K, vec_bytes, "fish_scales_ops::quantize_1x128", "x")

        m_pad = (M + 3) & ~3
        k_blocks = (K + 127) >> 7
        scales = torch.empty((m_pad, k_blocks), dtype=torch.float32, device=dev)
        if M == 0 or K == 0:
            return torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=dev), scales

        k_aligned = k_blocks << 7
        if K != k_aligned:
            x_use = F.pad(x2, (0, k_aligned - K), value=0.0).contiguous()
            x_q_pad = torch.empty((M, k_aligned), dtype=torch.float8_e4m3fn, device=dev)
        else:
            # If 4-byte aligned (not 8-byte), clone once into fresh 16B-aligned buffer for LDG.64
            x_use = x2 if ((x2.data_ptr() & 7) == 0) else x2.clone()
            x_q_pad = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)

        bf16_floor = 0 if k512 else 1
        zero_pad_rows = 1
        rows_to_run = m_pad if zero_pad_rows else M
        work_warps = self._quantize_1x128_work_warps(x_use, x_q_pad, rows_to_run, k_blocks)
        grid_x = fast_grid(work_warps, self.flat_cap, self.stride_cap)
        with device_guard(dev):
            get_kernel(f"quantize_1x128_fp32_{self._ARCH_SUFFIX}", self.sm_major)(
                x_use.view(-1).view(torch.int64),
                x_q_pad.view(-1).view(torch.int32),
                scales.view(-1),
                M,
                k_aligned,
                m_pad,
                1 if use_ue8m0 else 0,
                bf16_floor,
                zero_pad_rows,
                grid_x,
                self.pdl,
            )

        x_q = x_q_pad[:, :K].contiguous() if K != k_aligned else x_q_pad
        return x_q.view(x.shape), scales

    def _quantize_1x128_work_warps(
        self,
        x_use: torch.Tensor,
        x_q_pad: torch.Tensor,
        rows_to_run: int,
        k_blocks: int,
    ) -> int:
        return rows_to_run * k_blocks

    def quantize_128x128(self, w: torch.Tensor, use_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        N, K = int(w.shape[0]), int(w.shape[1])
        n_blocks = ceil_div(N, 128)
        k_blocks = ceil_div(K, 128)
        w_q = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=w.device)
        scales = torch.empty((n_blocks, k_blocks), dtype=torch.float32, device=w.device)
        if N > 0 and K > 0:
            total_tiles = n_blocks * k_blocks
            grid_x = min(total_tiles, self.sm_count * 16)
            with device_guard(w.device):
                get_kernel(f"quantize_128x128_{self._ARCH_SUFFIX}", self.sm_major)(
                    w.view(-1).view(torch.uint16),
                    w_q.view(-1).view(torch.uint8),
                    scales.view(-1),
                    N,
                    K,
                    1 if use_ue8m0 else 0,
                    grid_x,
                )
        return w_q, scales

    def quantize_1x128_sorted_gather_sm90(
        self,
        x: torch.Tensor,
        flat_to_sorted: torch.Tensor,
        p_max: int,
        topk: int,
        x_q: torch.Tensor | None = None,
        sa: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = "fish_scales_ops::quantize_1x128_sorted_gather_sm90"
        dev = x.device
        M, K = int(x.shape[0]), int(x.shape[1])
        P_max = int(p_max)
        tk = int(topk)
        R = int(flat_to_sorted.numel())
        if K % 128 != 0:
            raise RuntimeError("K must be a multiple of 128")
        Kb = K // 128
        sfa_ld = ceil_div(P_max, 4) * 4

        if R > 0 and tk > 0:
            n_tokens = ceil_div(R, tk)
            x_vec = 8 if n_tokens < 32 else (16 if (x.data_ptr() & 15) == 0 else 8)
            xq_vec = 4 if n_tokens < 32 else 8
        else:
            n_tokens = 0
            x_vec = 2
            xq_vec = 1

        require_bf16_vector_aligned(x, M, K, x_vec, op, "x")

        if x_q is not None:
            if not (x_q.is_cuda and x_q.dtype == torch.float8_e4m3fn and x_q.is_contiguous()):
                raise RuntimeError(f"{op}: x_q must be contiguous CUDA float8_e4m3fn")
            if x_q.device != dev or tuple(x_q.shape) != (P_max, K):
                raise RuntimeError(f"{op}: x_q must be on {dev} with shape ({P_max}, {K}), got {tuple(x_q.shape)}")
            require_out_aligned(x_q, P_max, K, xq_vec, op, "x_q")
            xq_out = x_q
        else:
            xq_out = torch.empty((P_max, K), dtype=torch.float8_e4m3fn, device=dev)

        if sa is not None:
            if not (sa.is_cuda and sa.dtype == torch.float32 and sa.is_contiguous()):
                raise RuntimeError(f"{op}: sa must be contiguous CUDA float32")
            if sa.device != dev or tuple(sa.shape) != (Kb, sfa_ld):
                raise RuntimeError(f"{op}: sa must be on {dev} with shape ({Kb}, {sfa_ld}), got {tuple(sa.shape)}")
            sa_out = sa
        else:
            sa_out = torch.empty((Kb, sfa_ld), dtype=torch.float32, device=dev)

        if R <= 0 or tk <= 0 or M <= 0 or P_max <= 0 or K == 0:
            return xq_out, sa_out

        return self._launch_sorted_gather(x, flat_to_sorted, xq_out, sa_out, M, K, P_max, tk, R, Kb, sfa_ld, n_tokens)

    def _launch_sorted_gather(
        self,
        x: torch.Tensor,
        flat_to_sorted: torch.Tensor,
        xq_out: torch.Tensor,
        sa_out: torch.Tensor,
        M: int,
        K: int,
        P_max: int,
        tk: int,
        R: int,
        Kb: int,
        sfa_ld: int,
        n_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = x.device
        with device_guard(dev):
            tok_q, tok_s = self.quantize_1x128(x, use_ue8m0=False)
            dst = flat_to_sorted.reshape(-1).to(torch.int64)
            r_idx = torch.arange(R, device=dev, dtype=torch.int64)
            tok_idx = r_idx // tk
            valid = (dst >= 0) & (dst < P_max) & (tok_idx < M)
            safe_tok = torch.where(tok_idx < M, tok_idx, 0)
            # Route each invalid entry to its own unique sentinel slot >= P_max / sfa_ld
            # so index_copy_ has zero duplicate destination indices and zero host syncs.
            safe_dst = torch.where(valid, dst, P_max + r_idx)

            xq_pad = torch.empty((P_max + R, K), dtype=torch.uint8, device=dev)
            xq_pad[:P_max].copy_(xq_out.view(torch.uint8))
            xq_pad.index_copy_(0, safe_dst, tok_q.view(torch.uint8).index_select(0, safe_tok))
            xq_out.view(torch.uint8).copy_(xq_pad[:P_max])

            safe_dst_sa = torch.where(valid, dst, sfa_ld + r_idx)
            m_pad = int(tok_s.shape[0])
            tok_s_km = tok_s.view(Kb, m_pad)
            sa_pad = torch.empty((Kb, sfa_ld + R), dtype=torch.float32, device=dev)
            sa_pad[:, :sfa_ld].copy_(sa_out)
            sa_pad.index_copy_(1, safe_dst_sa, tok_s_km[:, :M].index_select(1, safe_tok))
            sa_out.copy_(sa_pad[:, :sfa_ld])
        return xq_out, sa_out
