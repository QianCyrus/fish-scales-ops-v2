"""Shared QuantBase class, validation, output allocation, and lazy ArchDispatcher."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from ..._core.device_ctx import ArchDispatcher, DeviceContext, device_guard
from ..._core.loader import get_kernel, get_tuning_table
from ..._core.routing import quant_gather_scatter_mode, quant_pdl_flag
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
    """Base class for per-architecture quantization & scale-repack backends.

    Holds shared validation, output allocation, grid/PDL parameters (computed
    lazily per device in __init__), and dispatches per-device via ArchDispatcher.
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
            from .sm90 import QuantSM90
            from .sm100 import QuantSM100
            from .sm120 import QuantSM120

            dispatcher = ArchDispatcher(
                "quant",
                {9: QuantSM90, 10: QuantSM100, 12: QuantSM120},
            )
            cls._DISPATCHER = dispatcher
        return dispatcher.get(device, op_name=op)

    def _require_blackwell(self, op: str) -> None:
        if self.sm_major not in (10, 12):
            raise NotImplementedError(f"{op}: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}")

    # ------------------------------------------------------------------
    # Shared dense MXFP8 1x32 implementations (overridden / refused by SM90)
    # ------------------------------------------------------------------

    def quantize_1x32(self, x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        self._require_blackwell("fish_scales_ops::quantize_1x32")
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

    def quantize_1x32_packed(
        self,
        x_c: torch.Tensor,
        M: int,
        K: int,
        out_shape: torch.Size | tuple[int, ...],
        use_ue8m0: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            f"fish_scales_ops::quantize_1x32_packed: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}"
        )

    def silu_chunk_mul_quantize_1x32(
        self,
        gu_c: torch.Tensor,
        M: int,
        inter: int,
        out_shape: tuple[int, ...],
        use_ue8m0: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            f"fish_scales_ops::silu_chunk_mul_quantize_1x32: requires sm_100/sm_103 or sm_120/sm_121, "
            f"got {self.ctx.arch_label}"
        )

    # ------------------------------------------------------------------
    # Dense BSFP8 1x128 / 128x128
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

    def quantize_1x128_contract(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            "quantize_1x128_contract is the activation quantizer of the sm_90 contract (fso.dense.quantize_activation); "
            f"this device is sm_{self.sm_major}x, whose contract is MXFP8 1x32 (quantize_1x32_packed)"
        )

    def quantize_1x128_packed(self, x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            f"fish_scales_ops::quantize_1x128_packed: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}"
        )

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

    # ------------------------------------------------------------------
    # Scale repacks
    # ------------------------------------------------------------------

    def repack_mxfp8_scales(self, scales_f32: torch.Tensor) -> torch.Tensor:
        self._require_blackwell("fish_scales_ops::repack_mxfp8_scales")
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
                get_kernel(f"repack_ue8m0_per_row_{self._ARCH_SUFFIX}", self.sm_major)(
                    packed.t().reshape(-1),
                    scales_f32.reshape(-1),
                    m_pad,
                    k_blocks_in,
                    k_blocks_out,
                    grid_x,
                )
        return packed

    def repack_fp8_act_scales(self, sx_f32: torch.Tensor, check: bool = True) -> torch.Tensor:
        raise NotImplementedError(
            f"fish_scales_ops::repack_fp8_act_scales: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}"
        )

    def repack_fp8_wgt_scales(self, sw_f32: torch.Tensor, check: bool = True) -> torch.Tensor:
        raise NotImplementedError(
            f"fish_scales_ops::repack_fp8_wgt_scales: requires sm_100/sm_103 or sm_120/sm_121, got {self.ctx.arch_label}"
        )

    # ------------------------------------------------------------------
    # Grouped MXFP8 1x32 quantizers (MoE masked + compact)
    # ------------------------------------------------------------------

    def alloc_grouped_gather_outputs(
        self,
        num_groups: int,
        m_cap: int,
        K: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            f"fish_scales_ops::quantize_1x32_grouped_gather: requires sm_100/sm_103 or sm_120/sm_121, "
            f"got {self.ctx.arch_label}"
        )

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
        self._require_blackwell(op_name)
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

    def alloc_silu_grouped_outputs(
        self,
        G: int,
        m_cap: int,
        inter: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            f"fish_scales_ops::silu_chunk_mul_quantize_1x32_grouped: requires sm_100/sm_103 or sm_120/sm_121, "
            f"got {self.ctx.arch_label}"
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
    ) -> None:
        self._require_blackwell(op_name)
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
                1 if use_ue8m0 else 0,
                1 if pairwise else 0,
                iters,
                grid_x,
                self.pdl,
            )

    # ------------------------------------------------------------------
    # sm_90 MoE 1x128 quant ops (SM90 overrides; SM100/SM120 inherit refusals / fallback)
    # ------------------------------------------------------------------

    def quantize_1x128_grouped_gather_sm90(
        self,
        x: torch.Tensor,
        slot_of_flat: torch.Tensor,
        topk: int,
        num_groups: int,
        m_cap: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("quantize_1x128_grouped_gather_sm90 is the sm_90 (H200) grouped path only")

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

    def silu_chunk_mul_quantize_1x128_grouped_sm90(
        self,
        gu: torch.Tensor,
        slot_of_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("silu_chunk_mul_quantize_1x128_grouped_sm90 is the sm_90 (H200) grouped path only")

    def silu_chunk_mul_quantize_1x128_sorted_sm90(
        self,
        gu: torch.Tensor,
        flat_to_sorted: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("silu_chunk_mul_quantize_1x128_sorted_sm90 is the sm_90 (H200) grouped path only")
