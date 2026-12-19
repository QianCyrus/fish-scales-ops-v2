"""Composable capability protocols & Blackwell MXFP8 mixin for quantization backends."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch

from ..._core.device_ctx import device_guard
from ..._core.loader import get_kernel
from ..._core.routing import quant_gather_scatter_mode
from .._align import require_bf16_vector_aligned, require_out_aligned
from .base import _leading_rows, fast_grid


@runtime_checkable
class MXFP8QuantCapable(Protocol):
    """Blackwell (sm_100 / sm_120) 1x32 MXFP8 & packed UE8M0 scale-repack capability."""

    def quantize_1x32(self, x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]: ...

    def quantize_1x32_packed(
        self,
        x_c: torch.Tensor,
        M: int,
        K: int,
        out_shape: torch.Size | tuple[int, ...],
        use_ue8m0: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def silu_chunk_mul_quantize_1x32(
        self,
        gu_c: torch.Tensor,
        M: int,
        inter: int,
        out_shape: tuple[int, ...],
        use_ue8m0: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def quantize_1x128_packed(self, x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]: ...

    def repack_mxfp8_scales(self, scales_f32: torch.Tensor) -> torch.Tensor: ...

    def repack_fp8_act_scales(self, sx_f32: torch.Tensor, check: bool = True) -> torch.Tensor: ...

    def repack_fp8_wgt_scales(self, sw_f32: torch.Tensor, check: bool = True) -> torch.Tensor: ...

    def alloc_grouped_gather_outputs(
        self, num_groups: int, m_cap: int, K: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def run_grouped_gather(
        self,
        x: torch.Tensor,
        slot_of_flat: torch.Tensor,
        topk: int,
        num_groups: int,
        m_cap: int,
        use_ue8m0: bool,
        x_q: torch.Tensor,
        packed: torch.Tensor,
        op_name: str,
    ) -> None: ...

    def alloc_silu_grouped_outputs(
        self, G: int, m_cap: int, inter: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def run_silu_grouped(
        self,
        gu: torch.Tensor,
        slot_of_flat: torch.Tensor,
        use_ue8m0: bool,
        pairwise: bool,
        dq: torch.Tensor,
        sd: torch.Tensor,
        op_name: str,
        *, allow_min_scale: bool = False,
    ) -> None: ...


@runtime_checkable
class HopperQuantCapable(Protocol):
    """Hopper (sm_90) 1x128 activation contract & grouped/sorted MoE quantizers."""

    def quantize_1x128_contract(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...

    def rmsnorm_quantize_1x128_contract(
        self, x: torch.Tensor, norm_weight: torch.Tensor, eps: float = 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def quantize_1x128_grouped_gather_sm90(
        self,
        x: torch.Tensor,
        slot_of_flat: torch.Tensor,
        topk: int,
        num_groups: int,
        m_cap: int,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def silu_chunk_mul_quantize_1x128_grouped_sm90(
        self, gu: torch.Tensor, slot_of_flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def silu_chunk_mul_quantize_1x128_sorted_sm90(
        self, gu: torch.Tensor, flat_to_sorted: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class BlackwellMXFP8QuantMixin:
    """Shared Blackwell (sm_100 + sm_120) 1x32 MXFP8 & grouped quantizer implementations.

    Mixed ONLY into `QuantSM100` and `QuantSM120` so `QuantBase` stays narrow and
    `QuantSM90` never inherits Blackwell-only MXFP8 methods.
    """

    def quantize_1x32(self, x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        dev = x.device
        K = int(x.size(-1))
        x_c = x if x.is_contiguous() else x.contiguous()
        M = _leading_rows(x_c)
        m_pad = (M + 3) & ~3
        k_blocks = K >> 5

        x_q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=dev)
        scales = torch.empty((m_pad, k_blocks), dtype=torch.float32, device=dev)
        if M > 0 and K > 0:
            work_warps = self._quantize_1x32_work_warps(x_c, x_q, M, K, m_pad, k_blocks)
            grid_x = fast_grid(work_warps, self.flat_cap, self.stride_cap)
            with device_guard(dev):
                get_kernel(f"quantize_1x32_fp32_{self._ARCH_SUFFIX}", self.sm_major)(
                    x_c.view(-1).view(torch.uint16),
                    x_q.view(-1).view(torch.uint8),
                    scales.view(-1),
                    M,
                    K,
                    m_pad,
                    1 if use_ue8m0 else 0,
                    grid_x,
                    self.pdl,
                )
        return x_q, scales

    def _quantize_1x32_work_warps(
        self,
        x_c: torch.Tensor,
        x_q: torch.Tensor,
        M: int,
        K: int,
        m_pad: int,
        k_blocks: int,
    ) -> int:
        return m_pad * k_blocks

    def _launch_grouped_gather_fast(
        self,
        x: torch.Tensor,
        slot_of_flat: torch.Tensor,
        n_pairs: int,
        M: int,
        topk: int,
        num_groups: int,
        m_cap: int,
        K: int,
        num_kp: int,
        use_ue8m0: bool,
        x_q: torch.Tensor,
        packed: torch.Tensor,
    ) -> bool:
        return False

    def run_grouped_gather(
        self,
        x: torch.Tensor,
        slot_of_flat: torch.Tensor,
        topk: int,
        num_groups: int,
        m_cap: int,
        use_ue8m0: bool,
        x_q: torch.Tensor,
        packed: torch.Tensor,
        op_name: str,
    ) -> None:
        dev = x.device
        M, K = int(x.shape[0]), int(x.shape[1])
        if K % 128 != 0:
            raise RuntimeError("K must be a multiple of 128")
        if topk < 1:
            raise RuntimeError("topk must be >= 1")
        if m_cap < 1 or m_cap % 4 != 0:
            raise RuntimeError("m_cap must be a positive multiple of 4")
        n_pairs = M * topk
        if slot_of_flat.numel() != n_pairs:
            raise RuntimeError("slot_of_flat must have M * topk entries")

        require_bf16_vector_aligned(x, M, K, 8, op_name, "x")
        require_out_aligned(x_q, num_groups * m_cap, K, 4, op_name, "x_q")
        if int(x_q.numel()) < num_groups * m_cap * K:
            raise ValueError(
                f"{op_name}: x_q has {int(x_q.numel())} elements, below required {num_groups * m_cap * K}"
            )
        num_kp = K >> 7
        req_packed = (
            num_groups * (((m_cap + 127) // 128) * 128) * num_kp
            if self.sm_major == 10
            else num_groups * num_kp * m_cap
        )
        if int(packed.numel()) < req_packed:
            raise ValueError(
                f"{op_name}: packed has {int(packed.numel())} int32 words, below required {req_packed}"
            )

        if n_pairs == 0 or K == 0 or num_groups == 0:
            return
        if self._launch_grouped_gather_fast(
            x, slot_of_flat, n_pairs, M, topk, num_groups, m_cap, K, num_kp, use_ue8m0, x_q, packed
        ):
            return

        iters = 2 if ((num_kp & 1) == 0) else 1
        k_groups = num_kp // iters
        scatter_mode = quant_gather_scatter_mode(M, topk, k_groups, self.ctx)
        work_warps = (M * k_groups) if scatter_mode else (n_pairs * k_groups)
        grid_x = fast_grid(work_warps, self.flat_cap, self.stride_cap)

        with device_guard(dev):
            get_kernel(f"quantize_1x32_grouped_gather_{self._ARCH_SUFFIX}", self.sm_major)(
                x.view(-1).view(torch.int64),
                slot_of_flat.view(-1),
                x_q.view(-1).view(torch.int32),
                packed.view(-1),
                n_pairs,
                M,
                topk,
                m_cap,
                K,
                1 if use_ue8m0 else 0,
                iters,
                scatter_mode,
                grid_x,
                self.pdl,
            )

    def run_silu_grouped(
        self,
        gu: torch.Tensor,
        slot_of_flat: torch.Tensor,
        use_ue8m0: bool,
        pairwise: bool,
        dq: torch.Tensor,
        sd: torch.Tensor,
        op_name: str,
        *, allow_min_scale: bool = False,
    ) -> None:
        dev = gu.device
        if gu.dim() == 2:
            G, m_cap, two_inter = 1, int(gu.shape[0]), int(gu.shape[1])
        else:
            G, m_cap, two_inter = int(gu.shape[0]), int(gu.shape[1]), int(gu.shape[2])

        if two_inter % 2 != 0:
            raise RuntimeError("last dim must be even (gate || up)")
        inter = two_inter // 2
        if inter % 128 != 0:
            raise RuntimeError("INTER must be a multiple of 128")
        if m_cap % 4 != 0:
            raise RuntimeError("m_cap must be a multiple of 4")

        n_pairs = int(slot_of_flat.numel())
        num_kp = inter >> 7
        if int(dq.numel()) < G * m_cap * inter:
            raise ValueError(f"{op_name}: dq has {int(dq.numel())} elements, below required {G * m_cap * inter}")
        req_sd = G * (((m_cap + 127) // 128) * 128) * num_kp if self.sm_major == 10 else G * num_kp * m_cap
        if int(sd.numel()) < req_sd:
            raise ValueError(f"{op_name}: sd has {int(sd.numel())} int32 words, below required {req_sd}")
        if n_pairs > 0 and inter > 0:
            require_bf16_vector_aligned(gu, G * m_cap, two_inter, 16 if pairwise else 8, op_name, "gu")
            require_out_aligned(dq, G * m_cap, inter, 4, op_name, "dq")

        if n_pairs == 0 or inter == 0 or G == 0 or m_cap == 0:
            return
        iters = 2 if ((num_kp & 1) == 0) else 1
        k_groups = num_kp // iters
        grid_x = fast_grid(n_pairs * k_groups, self.flat_cap, self.stride_cap)

        with device_guard(dev):
            get_kernel(f"silu_chunk_mul_quantize_1x32_grouped_{self._ARCH_SUFFIX}", self.sm_major)(
                gu.view(-1).view(torch.int64),
                slot_of_flat.view(-1),
                dq.view(-1).view(torch.int32),
                sd.view(-1),
                n_pairs,
                m_cap,
                inter,
                2 if allow_min_scale else int(use_ue8m0),
                1 if pairwise else 0,
                iters,
                grid_x,
                self.pdl,
            )


__all__ = [
    "BlackwellMXFP8QuantMixin",
    "HopperQuantCapable",
    "MXFP8QuantCapable",
]
