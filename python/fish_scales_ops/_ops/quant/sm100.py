"""Blackwell datacenter (sm_100 / sm_103) quantization & scale-repack backend."""
from __future__ import annotations

import torch

from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.fast_divmod import fast_divmod_u32_params
from ..._core.loader import get_kernel, get_tuning_table
from ..._core.routing import quant_gather_scatter_mode
from .._align import require_bf16_vector_aligned, require_out_aligned
from .capabilities import BlackwellMXFP8QuantMixin
from .base import QuantBase, ceil_div, check_scales_are_ue8m0, fast_grid, require_contiguous_scale_2d


def _silu_1x32_wide_plan(M: int, k_blocks: int, use_ue8m0: bool, max_decode_m: int) -> tuple[str, int | None]:
    """The decode kernel owns its 2D grid. The general kernel takes a flat CTA count.

    Each eight-row tile adds a CTA per 128 columns. The fourth such tile
    reaches the wide kernel's entire padded CTA count.
    """
    # A column of the scale atom has 32 rows. A stale or malformed
    # tuning table must never let the kernel write into the next atom.
    if use_ue8m0 and type(max_decode_m) is int and 0 < M <= max_decode_m <= 32:
        return "silu_chunk_mul_quantize_1x32_decode_sm100", None
    return "silu_chunk_mul_quantize_1x32_wide_sm100", ((M + 127) >> 7) * 4 * k_blocks


class QuantSM100(BlackwellMXFP8QuantMixin, QuantBase):
    """Blackwell datacenter (sm_100f / sm_103a) MXFP8 & BSFP8 quantization backend."""

    _ARCH_SUFFIX: str = "sm100"

    def __init__(self, ctx: DeviceContext) -> None:
        super().__init__(ctx)
        host = get_tuning_table(ctx.sm_major)["host_family_select"]
        self._silu_decode_max_m = host.get("silu_1x32_decode_max_m", 0)

    def _launch_1x32_packed(
        self,
        wide_kname: str,
        narrow_kname: str,
        inp: torch.Tensor,
        x_q: torch.Tensor,
        M: int,
        k_or_inter: int,
        use_ue8m0: bool,
    ) -> torch.Tensor:
        k_blocks_out = k_or_inter >> 7
        m_pad = (M + 127) & ~127
        dev = inp.device
        packed = torch.empty((m_pad * k_blocks_out,), dtype=torch.int32, device=dev)
        if M > 0:
            total_words = m_pad * k_blocks_out
            if (inp.data_ptr() & 15) == 0 and (x_q.data_ptr() & 15) == 0 and total_words < (1 << 31):
                ctas = max(1, (total_words + 31) >> 5)
                sm = self.sm_count
                full_wave = sm << 3
                if ctas <= full_wave:
                    grid_x = ctas
                else:
                    waves = (ctas + full_wave - 1) // full_wave
                    per_sm = max(5, min(8, (ctas + waves * sm - 1) // (waves * sm)))
                    grid_x = sm * per_sm
                kp_mul, kp_slo, kp_shi = fast_divmod_u32_params(k_blocks_out)
                with device_guard(dev):
                    get_kernel(wide_kname, 10)(
                        inp.view(-1).view(torch.uint32),
                        x_q.view(-1).view(torch.uint32),
                        packed,
                        M,
                        k_or_inter,
                        m_pad,
                        1 if use_ue8m0 else 0,
                        kp_mul,
                        kp_slo,
                        kp_shi,
                        grid_x,
                        self.pdl,
                    )
            else:
                iters = 2 if ((k_blocks_out & 1) == 0) else 1
                grid_x = fast_grid(m_pad * (k_blocks_out // iters), self.flat_cap, self.stride_cap)
                with device_guard(dev):
                    get_kernel(narrow_kname, 10)(
                        inp.view(-1).view(torch.int64),
                        x_q.view(-1).view(torch.int32),
                        packed,
                        M,
                        k_or_inter,
                        m_pad,
                        1 if use_ue8m0 else 0,
                        iters,
                        grid_x,
                        self.pdl,
                    )
        return packed

    def quantize_1x32_packed(
        self,
        x_c: torch.Tensor,
        M: int,
        K: int,
        out_shape: torch.Size | tuple[int, ...],
        use_ue8m0: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_q = torch.empty(out_shape, dtype=torch.float8_e4m3fn, device=x_c.device)
        packed = self._launch_1x32_packed(
            "quantize_1x32_packed_wide_sm100",
            "quantize_1x32_packed_narrow_sm100",
            x_c,
            x_q,
            M,
            K,
            use_ue8m0,
        )
        return x_q, packed

    def silu_chunk_mul_quantize_1x32(
        self,
        gu_c: torch.Tensor,
        M: int,
        inter: int,
        out_shape: tuple[int, ...],
        use_ue8m0: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = gu_c.device
        x_q = torch.empty(out_shape, dtype=torch.float8_e4m3fn, device=dev)
        k_blocks_out = inter >> 7
        m_pad = (M + 127) & ~127
        total_words = m_pad * k_blocks_out
        packed = torch.empty((total_words,), dtype=torch.int32, device=dev)
        if M > 0 and k_blocks_out > 0:
            if (gu_c.data_ptr() & 15) == 0 and (x_q.data_ptr() & 15) == 0 and total_words < (1 << 31):
                name, grid_x = _silu_1x32_wide_plan(
                    M, k_blocks_out, use_ue8m0, self._silu_decode_max_m
                )
                with device_guard(dev):
                    kernel = get_kernel(name, 10)
                    if grid_x is None:
                        # Keep native BF16 and FP8 views for ordinary 2D inputs.
                        gu = gu_c if gu_c.ndim == 2 else gu_c.view(M, 2 * inter)
                        q = x_q if x_q.ndim == 2 else x_q.view(M, inter)
                        kernel(gu, q, packed, M, inter, self.pdl)
                    else:
                        kernel(
                            gu_c.view(-1).view(torch.uint32),
                            x_q.view(-1).view(torch.uint32),
                            packed, M, inter, m_pad, 1 if use_ue8m0 else 0,
                            *fast_divmod_u32_params(k_blocks_out), grid_x, self.pdl,
                        )
            else:
                iters = 2 if ((k_blocks_out & 1) == 0) else 1
                grid_x = fast_grid(m_pad * (k_blocks_out // iters), self.flat_cap, self.stride_cap)
                with device_guard(dev):
                    get_kernel("silu_chunk_mul_quantize_1x32_narrow_sm100", 10)(
                        gu_c.view(-1).view(torch.int64),
                        x_q.view(-1).view(torch.int32),
                        packed,
                        M,
                        inter,
                        m_pad,
                        1 if use_ue8m0 else 0,
                        iters,
                        grid_x,
                        self.pdl,
                    )
        return x_q, packed

    def quantize_1x128(self, x: torch.Tensor, use_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        dev = x.device
        K = x.size(-1)
        M = x.size(0) if x.dim() == 2 else (x.numel() // K)
        x2 = x.view(M, K)
        k512 = (K & 511) == 0

        if ((K & 127) != 0) or ((x2.data_ptr() & 15) != 0):
            return super().quantize_1x128(x, use_ue8m0=use_ue8m0)

        require_bf16_vector_aligned(x2, M, K, 16, "fish_scales_ops::quantize_1x128", "x")
        m_pad = (M + 3) & ~3
        k_blocks = K >> 7
        scales = torch.empty((m_pad, k_blocks), dtype=torch.float32, device=dev)
        if M == 0:
            return torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=dev), scales

        num_groups = m_pad * k_blocks
        if num_groups >= (1 << 31):
            return super().quantize_1x128(x, use_ue8m0=use_ue8m0)

        x_q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
        if (x_q.data_ptr() & 15) != 0:
            return super().quantize_1x128(x, use_ue8m0=use_ue8m0)

        bf16_floor = 0 if k512 else 1
        zero_pad_rows = 1
        max_ctas = self.sm_count * 6
        grid_x = max(1, min(ceil_div(num_groups, 32), max_ctas))
        kg_mul, kg_slo, kg_shi = fast_divmod_u32_params(k_blocks)
        with device_guard(dev):
            get_kernel("quantize_1x128_lanes_sm100", 10)(
                x2.view(-1).view(torch.uint32),
                x_q.view(-1).view(torch.uint32),
                scales.view(-1),
                M,
                K,
                m_pad,
                1 if use_ue8m0 else 0,
                bf16_floor,
                zero_pad_rows,
                kg_mul,
                kg_slo,
                kg_shi,
                grid_x,
                self.pdl,
            )
        return x_q.view(x.shape), scales

    def quantize_1x128_packed(self, x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        dev = x.device
        K = x.size(-1)
        M = x.size(0) if x.dim() == 2 else (x.numel() // K)
        k_blocks_in = K >> 7
        x_q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=dev)

        m_pad128 = (M + 127) & ~127
        packed = torch.empty((m_pad128 * k_blocks_in,), dtype=torch.int32, device=dev)
        if M > 0:
            x_use = x if ((x.data_ptr() & 7) == 0) else x.clone()
            bf16_floor = 0 if ((K & 511) == 0) else 1
            num_groups = m_pad128 * k_blocks_in
            kp_mul, kp_slo, kp_shi = fast_divmod_u32_params(k_blocks_in)
            if ((x_use.data_ptr() & 15) == 0) and ((x_q.data_ptr() & 15) == 0):
                grid_x = max(1, min(ceil_div(num_groups, 32), self.sm_count * 8))
            else:
                grid_x = fast_grid(num_groups, self.flat_cap, self.stride_cap)
            with device_guard(dev):
                get_kernel("quantize_1x128_packed_sm100", 10)(
                    x_use.view(-1).view(torch.int64),
                    x_q.view(-1).view(torch.int32),
                    packed,
                    M,
                    K,
                    m_pad128,
                    1 if use_ue8m0 else 0,
                    bf16_floor,
                    kp_mul,
                    kp_slo,
                    kp_shi,
                    grid_x,
                    self.pdl,
                )
        return x_q, packed

    def repack_mxfp8_scales(self, scales_f32: torch.Tensor) -> torch.Tensor:
        require_contiguous_scale_2d(scales_f32, "fish_scales_ops::repack_mxfp8_scales", "scales_f32")
        m_pad4 = int(scales_f32.shape[0])
        k_blocks_in = int(scales_f32.shape[1])
        if m_pad4 % 4 != 0:
            raise RuntimeError("scales.size(0) must be a multiple of 4")
        if k_blocks_in % 4 != 0:
            raise RuntimeError("K/32 must be a multiple of 4 (= K%128 == 0)")

        k_blocks_out = k_blocks_in >> 2
        m_blocks = ceil_div(m_pad4, 128)
        m_pad128 = m_blocks << 7
        dev = scales_f32.device
        packed = torch.empty((m_pad128 * k_blocks_out,), dtype=torch.int32, device=dev)
        if m_pad4 > 0 and k_blocks_out > 0:
            total_atoms = m_blocks * k_blocks_out
            # 4 warps/CTA (128 threads, REG=32) -> 4 atoms/CTA; cap at 32 CTAs/SM for persistent stride.
            ctas = ceil_div(total_atoms, 4)
            grid_x = min(ctas, self.sm_count * 32)
            mb_mul, mb_slo, mb_shi = fast_divmod_u32_params(m_blocks)
            with device_guard(dev):
                get_kernel("repack_ue8m0_atom128x4_sm100", 10)(
                    packed,
                    scales_f32.reshape(-1),
                    m_pad4,
                    m_blocks,
                    k_blocks_in,
                    k_blocks_out,
                    mb_mul,
                    mb_slo,
                    mb_shi,
                    grid_x,
                    self.pdl,
                )
        return packed

    def repack_fp8_act_scales(self, sx_f32: torch.Tensor, check: bool = True) -> torch.Tensor:
        m_pad = int(sx_f32.shape[0])
        k_blocks_in = int(sx_f32.shape[1])
        if m_pad % 4 != 0:
            raise RuntimeError("sx_f32.size(0) must be a multiple of 4")
        if check:
            check_scales_are_ue8m0(sx_f32, "repack_fp8_act_scales: activation scales")

        m_pad128 = ceil_div(m_pad, 128) * 128
        packed = torch.empty((m_pad128 * k_blocks_in,), dtype=torch.int32, device=sx_f32.device)
        if m_pad128 > 0 and k_blocks_in > 0:
            total = m_pad128 * k_blocks_in
            grid_x = min(ceil_div(total, 256), self.sm_count * 24)
            fn = get_kernel("repack_ue8m0_1x128_atom_sm100", 10)
            with device_guard(sx_f32.device):
                fn(
                    packed,
                    sx_f32.contiguous().reshape(-1),
                    m_pad,
                    m_pad,
                    m_pad128,
                    k_blocks_in,
                    grid_x,
                )
        return packed

    def repack_fp8_wgt_scales(self, sw_f32: torch.Tensor, check: bool = True) -> torch.Tensor:
        n_blocks_in = int(sw_f32.shape[0])
        k_blocks_in = int(sw_f32.shape[1])
        if check:
            check_scales_are_ue8m0(sw_f32, "repack_fp8_wgt_scales: weight scales")

        n = n_blocks_in * 128
        packed = torch.empty((n * k_blocks_in,), dtype=torch.int32, device=sw_f32.device)
        if n > 0 and k_blocks_in > 0:
            total = n * k_blocks_in
            grid_x = min(ceil_div(total, 256), self.sm_count * 24)
            fn = get_kernel("repack_ue8m0_128x128_atom_sm100", 10)
            with device_guard(sw_f32.device):
                fn(
                    packed,
                    sw_f32.contiguous().reshape(-1),
                    n,
                    n_blocks_in,
                    n,
                    k_blocks_in,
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
        m_cap_pad128 = ceil_div(m_cap, 128) * 128
        packed = torch.zeros((num_groups, m_cap_pad128 * kp), dtype=torch.int32, device=device)
        return x_q, packed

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
        if not (use_ue8m0 and (x.data_ptr() & 15) == 0 and (x_q.data_ptr() & 15) == 0):
            return False
        scatter_mode = quant_gather_scatter_mode(M, topk, num_kp, self.ctx, warps_per_cta=16)
        work_groups = (M * num_kp) if scatter_mode else (n_pairs * num_kp)
        ctas = max(1, (work_groups + 15) >> 4)
        grid_x = min(ctas, self.sm_count * 32)
        fn = get_kernel("quantize_1x32_grouped_gather_wide_sm100", 10)
        with device_guard(x.device):
            fn(
                x.view(-1).view(torch.uint32),
                slot_of_flat.reshape(-1),
                x_q.view(-1).view(torch.uint32),
                packed.reshape(-1),
                n_pairs,
                M,
                topk,
                num_groups,
                m_cap,
                K,
                scatter_mode,
                grid_x,
                self.pdl,
            )
        return True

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
        *,
        blk0: torch.Tensor | None = None,
        masked_m: torch.Tensor | None = None,
        se_expert0: int = -1,
        num_se: int = 0,
    ) -> None:
        if int(num_se) == 0:
            super().run_grouped_gather(
                x, slot_of_flat, topk, num_groups, m_cap, use_ue8m0, x_q, packed, op_name,
            )
            return
        if num_groups != 1:
            raise ValueError(f"{op_name}: shared-expert gather requires compact layout (num_groups=1), got {num_groups}")
        if blk0 is None or masked_m is None or int(se_expert0) < 0:
            raise ValueError(f"{op_name}: shared-expert gather requires blk0, masked_m, se_expert0 >= 0")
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
        require_out_aligned(x_q, m_cap, K, 4, op_name, "x_q")
        if int(x_q.numel()) < m_cap * K:
            raise ValueError(
                f"{op_name}: x_q has {int(x_q.numel())} elements, below required {m_cap * K}"
            )
        num_kp = K >> 7
        req_packed = (((m_cap + 127) // 128) * 128) * num_kp
        if int(packed.numel()) < req_packed:
            raise ValueError(
                f"{op_name}: packed has {int(packed.numel())} int32 words, below required {req_packed}"
            )

        if n_pairs == 0 or K == 0:
            return

        sof = slot_of_flat.reshape(-1)
        blk0_arg = blk0.reshape(-1)
        mm_arg = masked_m.reshape(-1)
        if use_ue8m0 and (x.data_ptr() & 15) == 0 and (x_q.data_ptr() & 15) == 0:
            scatter_mode = quant_gather_scatter_mode(M, topk, num_kp, self.ctx, warps_per_cta=16)
            work_groups = (M * num_kp) if scatter_mode else (n_pairs * num_kp)
            ctas = max(1, (work_groups + 15) >> 4)
            grid_x = min(ctas, self.sm_count * 32)
            fn = get_kernel("quantize_1x32_grouped_gather_wide_se_sm100", 10)
            with device_guard(dev):
                fn(
                    x.view(-1).view(torch.uint32),
                    sof,
                    x_q.view(-1).view(torch.uint32),
                    packed.reshape(-1),
                    blk0_arg,
                    mm_arg,
                    n_pairs,
                    M,
                    topk,
                    K,
                    scatter_mode,
                    int(se_expert0),
                    int(num_se),
                    grid_x,
                    self.pdl,
                )
            return

        iters = 2 if ((num_kp & 1) == 0) else 1
        k_groups = num_kp // iters
        scatter_mode = quant_gather_scatter_mode(M, topk, k_groups, self.ctx)
        work_warps = (M * k_groups) if scatter_mode else (n_pairs * k_groups)
        grid_x = fast_grid(work_warps, self.flat_cap, self.stride_cap)
        with device_guard(dev):
            get_kernel("quantize_1x32_grouped_gather_se_sm100", 10)(
                x.view(-1).view(torch.int64),
                sof,
                x_q.view(-1).view(torch.int32),
                packed.view(-1),
                blk0_arg,
                mm_arg,
                n_pairs,
                M,
                topk,
                m_cap,
                K,
                1 if use_ue8m0 else 0,
                iters,
                scatter_mode,
                int(se_expert0),
                int(num_se),
                grid_x,
                self.pdl,
            )

    def alloc_silu_grouped_outputs(
        self,
        G: int,
        m_cap: int,
        inter: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kp = inter // 128
        dq = torch.empty((G, m_cap, inter), dtype=torch.float8_e4m3fn, device=device)
        m_cap_pad128 = ceil_div(m_cap, 128) * 128
        sd = torch.zeros((G, m_cap_pad128 * kp), dtype=torch.int32, device=device)
        return dq, sd
