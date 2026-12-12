"""Blackwell consumer/prosumer (sm_120 / sm_121) quantization & scale-repack backend."""
from __future__ import annotations

import torch

from ..._core.device_ctx import device_guard
from ..._core.loader import get_kernel
from .base import QuantBase, ceil_div, check_scales_are_ue8m0, fast_grid, require_contiguous_scale_2d
from .capabilities import BlackwellMXFP8QuantMixin


class QuantSM120(BlackwellMXFP8QuantMixin, QuantBase):
    """Blackwell (sm_120a / sm_121) MXFP8 & BSFP8 quantization backend."""

    _ARCH_SUFFIX: str = "sm120"

    def _quantize_1x32_work_warps(
        self,
        x_c: torch.Tensor,
        x_q: torch.Tensor,
        M: int,
        K: int,
        m_pad: int,
        k_blocks: int,
    ) -> int:
        if (K & 255) == 0 and (x_c.data_ptr() & 15) == 0 and (x_q.data_ptr() & 7) == 0:
            return m_pad * (K >> 8)
        return m_pad * k_blocks

    def _launch_1x32_packed(
        self,
        kname: str,
        inp: torch.Tensor,
        x_q: torch.Tensor,
        M: int,
        k_or_inter: int,
        use_ue8m0: bool,
    ) -> torch.Tensor:
        k_blocks_out = k_or_inter >> 7
        m_pad = (M + 3) & ~3
        dev = inp.device
        packed_km = torch.empty((k_blocks_out, m_pad), dtype=torch.int32, device=dev)
        if M > 0 and k_blocks_out > 0:
            iters = 2 if ((k_blocks_out & 1) == 0) else 1
            grid_x = fast_grid(m_pad * (k_blocks_out // iters), self.flat_cap, self.stride_cap)
            with device_guard(dev):
                get_kernel(kname, 12)(
                    inp.view(-1).view(torch.int64),
                    x_q.view(-1).view(torch.int32),
                    packed_km.view(-1),
                    M,
                    k_or_inter,
                    m_pad,
                    1 if use_ue8m0 else 0,
                    iters,
                    grid_x,
                    self.pdl,
                )
        return packed_km.t()

    def quantize_1x32_packed(
        self,
        x_c: torch.Tensor,
        M: int,
        K: int,
        out_shape: torch.Size | tuple[int, ...],
        use_ue8m0: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_q = torch.empty(out_shape, dtype=torch.float8_e4m3fn, device=x_c.device)
        packed = self._launch_1x32_packed("quantize_1x32_packed_sm120", x_c, x_q, M, K, use_ue8m0)
        return x_q, packed

    def silu_chunk_mul_quantize_1x32(
        self,
        gu_c: torch.Tensor,
        M: int,
        inter: int,
        out_shape: tuple[int, ...],
        use_ue8m0: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_q = torch.empty(out_shape, dtype=torch.float8_e4m3fn, device=gu_c.device)
        packed = self._launch_1x32_packed("silu_chunk_mul_quantize_1x32_sm120", gu_c, x_q, M, inter, use_ue8m0)
        return x_q, packed

    def _quantize_1x128_work_warps(
        self,
        x_use: torch.Tensor,
        x_q_pad: torch.Tensor,
        rows_to_run: int,
        k_blocks: int,
    ) -> int:
        if (k_blocks & 1) == 0 and (x_use.data_ptr() & 15) == 0 and (x_q_pad.data_ptr() & 7) == 0:
            return rows_to_run * (k_blocks >> 1)
        return rows_to_run * k_blocks

    def quantize_1x128_packed(self, x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        dev = x.device
        K = x.size(-1)
        M = x.size(0) if x.dim() == 2 else (x.numel() // K if K > 0 else int(x.shape[:-1].numel()))
        k_blocks_in = K >> 7
        k_words = (k_blocks_in + 3) >> 2
        x_q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=dev)

        m_pad = (M + 3) & ~3
        packed = torch.empty((m_pad, k_words), dtype=torch.int32, device=dev)
        if M > 0 and k_words > 0:
            x_use = x if ((x.data_ptr() & 7) == 0) else x.clone()
            bf16_floor = 0 if ((K & 511) == 0) else 1
            grid_x = fast_grid(m_pad * k_words, self.flat_cap, self.stride_cap)
            with device_guard(dev):
                get_kernel("quantize_1x128_packed_sm120", 12)(
                    x_use.view(-1).view(torch.int64),
                    x_q.view(-1).view(torch.int32),
                    packed.view(-1),
                    M,
                    K,
                    m_pad,
                    1 if use_ue8m0 else 0,
                    bf16_floor,
                    grid_x,
                    self.pdl,
                )
        return x_q, packed

    def repack_mxfp8_scales(self, scales_f32: torch.Tensor) -> torch.Tensor:
        require_contiguous_scale_2d(scales_f32, "fish_scales_ops::repack_mxfp8_scales", "scales_f32")
        m_pad = int(scales_f32.shape[0])
        k_blocks_in = int(scales_f32.shape[1])
        if m_pad % 4 != 0:
            raise RuntimeError("scales.size(0) must be a multiple of 4")
        if k_blocks_in % 4 != 0:
            raise RuntimeError("K/32 must be a multiple of 4 (= K%128 == 0)")

        k_blocks_out = k_blocks_in // 4
        packed = torch.empty_strided((m_pad, k_blocks_out), (1, m_pad), dtype=torch.int32, device=scales_f32.device)
        if m_pad > 0 and k_blocks_out > 0:
            total = m_pad * k_blocks_out
            grid_x = min(ceil_div(total, 256), self.sm_count * 24)
            with device_guard(scales_f32.device):
                get_kernel("repack_ue8m0_per_row_sm120", 12)(
                    packed.t().reshape(-1),
                    scales_f32.reshape(-1),
                    m_pad,
                    k_blocks_in,
                    k_blocks_out,
                    grid_x,
                )
        return packed

    def repack_fp8_act_scales(self, sx_f32: torch.Tensor, check: bool = True) -> torch.Tensor:
        m_pad = int(sx_f32.shape[0])
        k_blocks_in = int(sx_f32.shape[1])
        if m_pad % 4 != 0:
            raise RuntimeError("sx_f32.size(0) must be a multiple of 4")
        if check:
            check_scales_are_ue8m0(sx_f32, "repack_fp8_act_scales: activation scales")

        k_blocks_out = ceil_div(k_blocks_in, 4)
        packed = torch.empty((m_pad, k_blocks_out), dtype=torch.int32, device=sx_f32.device)
        if m_pad > 0 and k_blocks_out > 0:
            if sx_f32.is_contiguous():
                sx_flat = sx_f32.reshape(-1)
            elif k_blocks_in > 1 and sx_f32.stride(0) <= sx_f32.stride(1):
                sx_flat = sx_f32.t().contiguous().reshape(-1)
            else:
                sx_flat = sx_f32.contiguous().reshape(-1)
            total = m_pad * k_blocks_out
            grid_x = min(ceil_div(total, 256), self.sm_count * 24)
            with device_guard(sx_f32.device):
                get_kernel("repack_ue8m0_per_row_sm120", 12)(
                    packed.reshape(-1),
                    sx_flat,
                    m_pad,
                    k_blocks_in,
                    k_blocks_out,
                    grid_x,
                )
        return packed

    def repack_fp8_wgt_scales(self, sw_f32: torch.Tensor, check: bool = True) -> torch.Tensor:
        n_blocks_in = int(sw_f32.shape[0])
        k_blocks_in = int(sw_f32.shape[1])
        if check:
            check_scales_are_ue8m0(sw_f32, "repack_fp8_wgt_scales: weight scales")

        n = n_blocks_in * 128
        n_pad = ceil_div(n, 4) * 4
        k_blocks_out = ceil_div(k_blocks_in, 4)
        packed = torch.empty((n_pad, k_blocks_out), dtype=torch.int32, device=sw_f32.device)
        if n_pad > 0 and k_blocks_out > 0:
            total = n_pad * k_blocks_out
            grid_x = min(ceil_div(total, 256), self.sm_count * 24)
            with device_guard(sw_f32.device):
                get_kernel("repack_ue8m0_expand_n_sm120", 12)(
                    packed.reshape(-1),
                    sw_f32.contiguous().reshape(-1),
                    n_pad,
                    n_blocks_in,
                    k_blocks_in,
                    k_blocks_out,
                    grid_x,
                )
        return packed

    def alloc_grouped_gather_outputs(
        self,
        num_groups: int,
        m_cap: int,
        K: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kp = K // 128
        x_q = torch.empty((num_groups, m_cap, K), dtype=torch.float8_e4m3fn, device=device)
        packed = torch.empty((num_groups, kp, m_cap), dtype=torch.int32, device=device)
        return x_q, packed

    def alloc_silu_grouped_outputs(
        self,
        G: int,
        m_cap: int,
        inter: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kp = inter // 128
        dq = torch.empty((G, m_cap, inter), dtype=torch.float8_e4m3fn, device=device)
        sd = torch.empty((G, kp, m_cap), dtype=torch.int32, device=device)
        return dq, sd
