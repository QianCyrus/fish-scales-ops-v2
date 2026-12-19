"""Hopper sm_90 quantization & grouped FP8 gather backends."""
from __future__ import annotations

import math

import torch

from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.fast_divmod import fast_divmod_u32_params
from ..._core.loader import get_kernel, get_tuning_table
from .._align import require_bf16_vector_aligned
from .base import QuantBase, ceil_div, fast_grid


class QuantSM90(QuantBase):
    """Hopper (sm_90a) 1x128 / 128x128 & MoE gather quantization backend."""

    _CTAS_PER_SM: int = 8
    _ARCH_SUFFIX: str = "sm90"

    def __init__(self, ctx: DeviceContext) -> None:
        super().__init__(ctx)
        q_cfg = get_tuning_table(9)["families"]["quant"]
        self.force_route = int(q_cfg.get("force_route", -1))
        self.scatter_min_waves = max(1, int(q_cfg.get("scatter_min_waves", 1)))

    def quantize_1x128(self, x: torch.Tensor, use_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        dev = x.device
        K = int(x.size(-1))
        M = int(x.size(0)) if x.dim() == 2 else int(math.prod(x.shape[:-1]))
        x2 = x.view(M, K)
        k512 = (K & 511) == 0

        use_sm90_lanes = (
            (not use_ue8m0)
            and ((K & 127) == 0)
            and ((x2.data_ptr() & 15) == 0)
            and (self.force_route != 1)
        )
        vec_bytes = 16 if use_sm90_lanes else (8 if k512 else 4)
        require_bf16_vector_aligned(x2, M, K, vec_bytes, "fish_scales_ops::quantize_1x128", "x")
        m_pad = (M + 3) & ~3
        k_blocks = (K + 127) >> 7
        scales = torch.empty((m_pad, k_blocks), dtype=torch.float32, device=dev)
        if M == 0 or K == 0:
            return torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=dev), scales

        bf16_floor = 0 if k512 else 1
        zero_pad_rows = 1 if k512 else 0
        x_q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
        rows_to_run = m_pad if zero_pad_rows else M
        if use_sm90_lanes and ((x_q.data_ptr() & 15) == 0):
            num_groups = rows_to_run * k_blocks
            # M <= 128: early PDL release (1-wave cap, overlaps small-grid consumer launch);
            # M > 128: late PDL release (39 regs = 6 CTAs/SM, uncapped multi-wave grid for balanced SM scheduling).
            if M <= 128:
                kname = "quantize_1x128_lanes_sm90"
                grid_x = max(1, min(ceil_div(num_groups, 32), self.sm_count * 6))
            else:
                kname = "quantize_1x128_lanes_late_sm90"
                grid_x = max(1, min(ceil_div(num_groups, 32), 65535))
            kg_mul, kg_slo, kg_shi = fast_divmod_u32_params(k_blocks)
            with device_guard(dev):
                get_kernel(kname, 9)(
                    x2.view(-1).view(torch.uint32),
                    x_q.view(-1).view(torch.uint32),
                    scales.reshape(-1),
                    M,
                    K,
                    m_pad,
                    bf16_floor,
                    zero_pad_rows,
                    kg_mul,
                    kg_slo,
                    kg_shi,
                    grid_x,
                    self.pdl,
                )
            return x_q.view(x.shape), scales

        num_groups = rows_to_run * k_blocks
        if ((K & 127) == 0) and ((x2.data_ptr() & 7) == 0) and ((x_q.data_ptr() & 7) == 0):
            fb_kernel = "quantize_1x128_fallback_lanes_sm90"
            grid_x = max(1, min(ceil_div(num_groups, 32), self.sm_count * 6))
        else:
            fb_kernel = "quantize_1x128_fallback_sm90"
            grid_x = fast_grid(num_groups, self.flat_cap, self.stride_cap)
        with device_guard(dev):
            get_kernel(fb_kernel, 9)(
                x2.view(-1).view(torch.uint16),
                x_q.view(-1).view(torch.uint8),
                scales.reshape(-1),
                M,
                K,
                m_pad,
                1 if use_ue8m0 else 0,
                bf16_floor,
                zero_pad_rows,
                grid_x,
                self.pdl,
            )
        return x_q.view(x.shape), scales

    def quantize_1x128_contract(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        M, K = int(x.shape[0]), int(x.shape[1])
        if K % 128 != 0:
            raise ValueError(f"quantize_1x128_contract: K must be a multiple of 128; got K={K}")
        use_lanes = (x.data_ptr() & 15) == 0
        if not use_lanes:
            require_bf16_vector_aligned(x, M, K, 4, "fish_scales_ops::quantize_1x128_contract", "x")

        m_pad = ceil_div(M, 4) * 4
        k_blocks = K // 128
        x_q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
        scales = torch.empty((m_pad, k_blocks), dtype=torch.float32, device=x.device)
        if M == 0 or K == 0:
            return x_q, scales

        if use_lanes and ((x_q.data_ptr() & 15) == 0) and (self.force_route != 1):
            num_groups = m_pad * k_blocks
            if M <= 128:
                kname = "quantize_1x128_lanes_sm90"
                grid_x = max(1, min(ceil_div(num_groups, 32), self.sm_count * 6))
            else:
                kname = "quantize_1x128_lanes_late_sm90"
                grid_x = max(1, min(ceil_div(num_groups, 32), 65535))
            kg_mul, kg_slo, kg_shi = fast_divmod_u32_params(k_blocks)
            with device_guard(x.device):
                get_kernel(kname, 9)(
                    x.view(-1).view(torch.uint32),
                    x_q.view(-1).view(torch.uint32),
                    scales.reshape(-1),
                    M,
                    K,
                    m_pad,
                    1,
                    1,
                    kg_mul,
                    kg_slo,
                    kg_shi,
                    grid_x,
                    self.pdl,
                )
        else:
            num_groups = m_pad * k_blocks
            if ((x.data_ptr() & 7) == 0) and ((x_q.data_ptr() & 7) == 0):
                fb_kernel = "quantize_1x128_fallback_lanes_sm90"
                grid_x = max(1, min(ceil_div(num_groups, 32), self.sm_count * 6))
            else:
                fb_kernel = "quantize_1x128_fallback_sm90"
                grid_x = fast_grid(num_groups, self.flat_cap, self.stride_cap)
            with device_guard(x.device):
                get_kernel(fb_kernel, 9)(
                    x.view(-1).view(torch.uint16),
                    x_q.view(-1).view(torch.uint8),
                    scales.reshape(-1),
                    M,
                    K,
                    m_pad,
                    0,
                    1,
                    1,
                    grid_x,
                    self.pdl,
                )
        return x_q, scales

    def rmsnorm_quantize_1x128_contract(
        self,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Producer-fused RMSNorm + 1x128 block-FP8 activation quantizer (activation contract v1).

        Returns `(xq [M, K] float8_e4m3fn, x_scale [align4(M), K/128] float32)` with M-fastest
        strides `(1, align4(M))` ready for zero-copy consumption by `fso.dense.linear`.
        Allocates fresh stream- & CUDA-Graph-pool-safe output tensors on every call.
        """
        M, K = int(x.shape[0]), int(x.shape[1])
        if (K & 127) != 0:
            raise ValueError(f"rmsnorm_quantize_1x128_contract: K must be a multiple of 128; got K={K}")
        m_pad = (M + 3) & ~3
        k_blocks = K >> 7
        dev = x.device
        if M == 0 or K == 0:
            return (
                torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev),
                torch.empty((k_blocks * m_pad,), dtype=torch.float32, device=dev).view(k_blocks, m_pad).t(),
            )

        if self.force_route != 1 and ((x.data_ptr() | norm_weight.data_ptr()) & 15) == 0:
            x_q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
            if (x_q.data_ptr() & 15) == 0:
                scales_flat = torch.empty((k_blocks * m_pad,), dtype=torch.float32, device=dev)
                sx_mfastest = scales_flat.view(k_blocks, m_pad).t()
                inv_k = 1.0 / float(K)
                grid_x = min(m_pad, 1024)
                pdl_mode = 0 if not self.pdl else (1 if m_pad <= self.sm_count else 2)
                with device_guard(dev):
                    get_kernel("rmsnorm_quantize_1x128_sm90", 9)(
                        x, norm_weight, x_q, scales_flat, M, K, m_pad, inv_k, float(eps), grid_x, pdl_mode
                    )
                return x_q, sx_mfastest

        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        normed = (xf * rstd * norm_weight.float()).to(torch.bfloat16).contiguous()
        xq_fb, sx_fb = self.quantize_1x128_contract(normed)
        return xq_fb, sx_fb.view(k_blocks, m_pad).t()

    def quantize_1x128_grouped_gather_sm90(
        self,
        x: torch.Tensor,
        slot_of_flat: torch.Tensor,
        topk: int,
        num_groups: int,
        m_cap: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = "fish_scales_ops::quantize_1x128_grouped_gather_sm90"
        dev = x.device
        M, K = int(x.shape[0]), int(x.shape[1])
        G = int(num_groups)
        tk = int(topk)
        mc = int(m_cap)
        if K % 128 != 0:
            raise RuntimeError("K must be a multiple of 128")
        if mc < 1 or mc % 4 != 0:
            raise RuntimeError("m_cap must be a positive multiple of 4")
        n_pairs = M * tk
        if slot_of_flat.numel() != n_pairs:
            raise RuntimeError("slot_of_flat must be [M*topk]")
        require_bf16_vector_aligned(x, M, K, 8, op, "x")

        kb = K // 128
        x_q = torch.empty((G, mc, K), dtype=torch.float8_e4m3fn, device=dev)
        sfa = torch.empty((G, kb, mc), dtype=torch.float32, device=dev)
        if n_pairs > 0 and tk > 0 and K > 0 and G > 0:
            grid_x = fast_grid(n_pairs * kb, self.flat_cap, self.stride_cap)
            kb_mul, kb_slo, kb_shi = fast_divmod_u32_params(kb)
            tk_mul, tk_slo, tk_shi = fast_divmod_u32_params(tk)
            mc_mul, mc_slo, mc_shi = fast_divmod_u32_params(mc)
            with device_guard(dev):
                get_kernel("quantize_1x128_grouped_gather_sm90", 9)(
                    x.view(-1).view(torch.uint32),
                    slot_of_flat.reshape(-1),
                    x_q.view(-1).view(torch.uint32),
                    sfa.reshape(-1),
                    n_pairs,
                    mc,
                    K,
                    kb_mul,
                    kb_slo,
                    kb_shi,
                    tk_mul,
                    tk_slo,
                    tk_shi,
                    mc_mul,
                    mc_slo,
                    mc_shi,
                    grid_x,
                    self.pdl,
                )
        return x_q, sfa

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
        if R <= 0 or tk <= 0 or K <= 0 or P_max <= 0:
            return xq_out, sa_out
        if n_tokens < 32 * self.scatter_min_waves:
            grid_x = fast_grid(R * Kb, self.flat_cap, self.stride_cap)
            kb_mul, kb_slo, kb_shi = fast_divmod_u32_params(Kb)
            tk_mul, tk_slo, tk_shi = fast_divmod_u32_params(tk)
            with device_guard(dev):
                get_kernel("quantize_1x128_sorted_gather_pair_sm90", 9)(
                    x.view(-1).view(torch.uint32),
                    flat_to_sorted.reshape(-1),
                    xq_out.view(-1).view(torch.uint32),
                    sa_out.reshape(-1),
                    R,
                    sfa_ld,
                    K,
                    kb_mul,
                    kb_slo,
                    kb_shi,
                    tk_mul,
                    tk_slo,
                    tk_shi,
                    grid_x,
                    self.pdl,
                )
        else:
            target_warps = 2048
            n_steps = ceil_div(K, 256)
            log2_chunks = 0
            while (1 << log2_chunks) < n_steps and (n_tokens << log2_chunks) < target_warps:
                log2_chunks += 1
            steps_per_chunk = ceil_div(n_steps, 1 << log2_chunks)
            log2_groups = 0
            while (1 << log2_groups) < tk and (n_tokens << (log2_chunks + log2_groups)) < target_warps:
                log2_groups += 1
            pairs_per_group = ceil_div(tk, 1 << log2_groups)
            n_items = n_tokens << (log2_chunks + log2_groups)
            vec16 = 1 if (x.data_ptr() & 15) == 0 else 0
            # 128-thread CTAs (4 warps/CTA, up to 16 resident CTAs/SM on Hopper)
            ctas = ceil_div(n_items, 4)
            wave128 = self.sm_count * 16
            grid_x = ctas if ctas <= wave128 * 16 else min(ctas, wave128 * 4)
            token_kernel = (
                "quantize_1x128_sorted_gather_token_late_sm90"
                if n_tokens > 512
                else "quantize_1x128_sorted_gather_token_sm90"
            )
            with device_guard(dev):
                get_kernel(token_kernel, 9)(
                    x.view(-1).view(torch.uint32),
                    flat_to_sorted.reshape(-1),
                    xq_out.view(-1).view(torch.uint32),
                    sa_out.reshape(-1),
                    R,
                    tk,
                    sfa_ld,
                    K,
                    steps_per_chunk,
                    log2_chunks,
                    pairs_per_group,
                    log2_groups,
                    n_items,
                    vec16,
                    grid_x,
                    self.pdl,
                )
        return xq_out, sa_out

    def silu_chunk_mul_quantize_1x128_grouped_sm90(
        self,
        gu: torch.Tensor,
        slot_of_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = "fish_scales_ops::silu_chunk_mul_quantize_1x128_grouped_sm90"
        dev = gu.device
        G, mc, two_inter = int(gu.shape[0]), int(gu.shape[1]), int(gu.shape[2])
        if two_inter % 2 != 0:
            raise RuntimeError("last dim must be even (gate || up)")
        inter = two_inter // 2
        if inter % 128 != 0:
            raise RuntimeError("INTER must be a multiple of 128")
        if mc % 4 != 0:
            raise RuntimeError("m_cap must be a multiple of 4")
        n_pairs = int(slot_of_flat.numel())
        if n_pairs > 0:
            require_bf16_vector_aligned(gu, G * mc, two_inter, 8, op, "gu")

        kb = inter // 128
        x_q = torch.empty((G, mc, inter), dtype=torch.float8_e4m3fn, device=dev)
        sfa = torch.empty((G, kb, mc), dtype=torch.float32, device=dev)
        if n_pairs > 0 and inter > 0 and G > 0 and mc > 0:
            grid_x = fast_grid(n_pairs * kb, self.flat_cap, self.stride_cap)
            kb_mul, kb_slo, kb_shi = fast_divmod_u32_params(kb)
            mc_mul, mc_slo, mc_shi = fast_divmod_u32_params(mc)
            with device_guard(dev):
                get_kernel("silu_chunk_mul_quantize_1x128_grouped_sm90", 9)(
                    gu.view(-1).view(torch.uint32),
                    slot_of_flat.reshape(-1),
                    x_q.view(-1).view(torch.uint32),
                    sfa.reshape(-1),
                    n_pairs,
                    mc,
                    inter,
                    kb_mul,
                    kb_slo,
                    kb_shi,
                    mc_mul,
                    mc_slo,
                    mc_shi,
                    grid_x,
                    self.pdl,
                )
        return x_q, sfa

    def silu_chunk_mul_quantize_1x128_sorted_sm90(
        self,
        gu: torch.Tensor,
        flat_to_sorted: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = "fish_scales_ops::silu_chunk_mul_quantize_1x128_sorted_sm90"
        dev = gu.device
        P_max, two_inter = int(gu.shape[0]), int(gu.shape[1])
        if two_inter % 2 != 0:
            raise RuntimeError("last dim must be even (gate || up)")
        inter = two_inter // 2
        if inter % 128 != 0:
            raise RuntimeError("INTER must be a multiple of 128")
        R = int(flat_to_sorted.numel())
        if R > 0:
            require_bf16_vector_aligned(gu, P_max, two_inter, 8, op, "gu")

        kb = inter // 128
        sfa_ld = ceil_div(P_max, 4) * 4
        x_q = torch.empty((P_max, inter), dtype=torch.float8_e4m3fn, device=dev)
        sfa = torch.empty((kb, sfa_ld), dtype=torch.float32, device=dev)
        if R > 0 and inter > 0 and P_max > 0:
            grid_x = fast_grid(R * kb, self.flat_cap, self.stride_cap)
            kb_mul, kb_slo, kb_shi = fast_divmod_u32_params(kb)
            with device_guard(dev):
                get_kernel("silu_chunk_mul_quantize_1x128_sorted_sm90", 9)(
                    gu.view(-1).view(torch.uint32),
                    flat_to_sorted.reshape(-1),
                    x_q.view(-1).view(torch.uint32),
                    sfa.reshape(-1),
                    R,
                    sfa_ld,
                    inter,
                    kb_mul,
                    kb_slo,
                    kb_shi,
                    grid_x,
                    self.pdl,
                )
        return x_q, sfa
