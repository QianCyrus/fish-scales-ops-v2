"""Hopper sm_90 (H200) MoE backend: 7 grouped block-FP8 GEMMs + sm_90 glue paths.

Migrated cleanly from `_ops/_moe_sm90.py` + sm_90 branches of `_ops/_moe_ops.py`:
- Uses `_core.loader.get_kernel(..., 9)` directly (no module-local `_KERNEL_CACHE`).
- Uses `_core.buffers.dummy_f32` (no module-local `_DUMMY_F32_CACHE`).
- Zero CUDA calls at import time.
"""
from __future__ import annotations

import os
from typing import ClassVar, Optional

import torch

from ..._core.buffers import dummy_f32
from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.fast_divmod import fast_divmod_u32_params
from ..._core.loader import get_kernel, get_tuning_table
from .._align import require_tma_aligned, require_tma_store_aligned
from .base import MoEBase, _ceil_div

_EVICT_NORMAL = 0x1000000000000000
_EVICT_FIRST = 0x12F0000000000000

_SWAPAB_KERNELS: dict[tuple[int, int], str] = {
    (16, 1): "moe_contig_swapab_128x16_s8_c1_sm90",
    (16, 2): "moe_contig_swapab_128x16_s4_c2_sm90",
    (32, 1): "moe_contig_swapab_128x32_s7_c1_sm90",
    (32, 2): "moe_contig_swapab_128x32_s4_c2_sm90",
    (64, 1): "moe_contig_swapab_128x64_s8_c1_sm90",
}

_SWAPAB_PAIR_KERNELS: dict[int, str] = {
    16: "moe_contig_swapab_pair_128x16_s4_c1_sm90",
    32: "moe_contig_swapab_pair_128x32_s4_c1_sm90",
    64: "moe_contig_swapab_pair_128x64_s4_c1_sm90",
}

_SWAPAB_SWIGLU_KERNELS: dict[tuple[int, int], str] = {
    (16, 1): "moe_contig_swapab_swiglu_128x16_s5_c1_sm90",
    (16, 2): "moe_contig_swapab_swiglu_128x16_s2_c2_sm90",
    (32, 1): "moe_contig_swapab_swiglu_128x32_s4_c1_sm90",
    (64, 1): "moe_contig_swapab_swiglu_128x64_s4_c1_sm90",
}

_SWAPAB_SPLIT_KERNELS: dict[int, str] = {
    16: "moe_contig_swapab_swiglu_split_64x16_s8_sm90",
    32: "moe_contig_swapab_swiglu_split_64x32_s8_sm90",
    64: "moe_contig_swapab_swiglu_split_64x64_s6_sm90",
}


def _align_up4(x: int) -> int:
    return (x + 3) // 4 * 4


def _swizzle_n16_params(
    num_major: int, num_minor: int, group_block: int = 16
) -> tuple[int, int, int, int, int, int, int, int]:
    """Host fast-divmod parameters for DeepGEMM kNumNBlocksPerGroup rasterization."""
    gb = max(1, int(group_block))
    swz = min(gb, num_minor)
    grp_blocks = num_major * swz
    grp_mul, grp_sh1, grp_sh2 = fast_divmod_u32_params(grp_blocks)
    rem = num_minor % gb
    last_n = rem if rem != 0 else gb
    last_mul, last_sh1, last_sh2 = fast_divmod_u32_params(last_n)
    return grp_blocks, grp_mul, grp_sh1, grp_sh2, last_n, last_mul, last_sh1, last_sh2


def _sm90_sa_col(sa: torch.Tensor, sfa_ld: int, kb: int, op: str) -> torch.Tensor:
    """Zero-copy [sfa_ld, kb] col-major (stride (1, sfa_ld)) view over physical [kb, sfa_ld] storage."""
    need = kb * sfa_ld
    if sa.numel() != need:
        raise RuntimeError(f"{op}: sa must have {need} elements ([{kb}, {sfa_ld}]), got {tuple(sa.shape)} ({sa.numel()})")
    if sa.dim() == 2 and int(sa.shape[0]) == kb and int(sa.shape[1]) == sfa_ld and sa.is_contiguous():
        return sa.t() if kb > 1 else sa.as_strided((sfa_ld, 1), (1, sfa_ld))
    if (
        sa.dim() == 2
        and int(sa.shape[0]) == sfa_ld
        and int(sa.shape[1]) == kb
        and sa.stride(0) == 1
        and (kb == 1 or sa.stride(1) == sfa_ld)
    ):
        return sa if (kb > 1 or sa.stride(1) == sfa_ld) else sa.as_strided((sfa_ld, 1), (1, sfa_ld))
    if sa.dim() == 1 and sa.is_contiguous():
        return sa.view(kb, sfa_ld).t() if kb > 1 else sa.as_strided((sfa_ld, 1), (1, sfa_ld))
    raise RuntimeError(
        f"{op}: sa must be contiguous [K/128, align4(P_max)] ([{kb}, {sfa_ld}]) or col-major [{sfa_ld}, {kb}] "
        f"(stride (1, {sfa_ld})), got shape={tuple(sa.shape)} stride={tuple(sa.stride())}"
    )


def _sm90_out_or_empty(
    out: Optional[torch.Tensor],
    sizes: tuple[int, ...],
    dtype: torch.dtype,
    like: torch.Tensor,
    op: str,
    name: str,
) -> torch.Tensor:
    if out is None:
        return torch.empty(sizes, dtype=dtype, device=like.device)
    if not (out.is_cuda and out.device == like.device):
        raise RuntimeError(f"{op}: {name} must be on {like.device}")
    if out.dtype != dtype:
        raise RuntimeError(f"{op}: {name} must be {dtype}, got {out.dtype}")
    if not out.is_contiguous():
        raise RuntimeError(f"{op}: {name} must be contiguous")
    if tuple(out.shape) != sizes:
        raise RuntimeError(f"{op}: {name} must be {sizes}, got {tuple(out.shape)}")
    return out


def _require_sm90_grouped_tma_operands(a_fp8: torch.Tensor, sa: torch.Tensor, w_fp8: torch.Tensor, op: str) -> None:
    if a_fp8.numel() == 0:
        return
    require_tma_aligned(a_fp8, op, "a_fp8")
    require_tma_aligned(sa, op, "sa")
    require_tma_aligned(w_fp8, op, "w_fp8")


_SWAPAB_CTAS_RESOLVED: Optional[int] = None
_SWAPAB_SPLIT_RESOLVED: Optional[int] = None
_SWAPAB_EVICT_FIRST_RESOLVED: Optional[int] = None


def _env_swapab_ctas() -> int:
    global _SWAPAB_CTAS_RESOLVED
    if _SWAPAB_CTAS_RESOLVED is not None:
        return _SWAPAB_CTAS_RESOLVED
    raw = os.environ.get("FSO_SWAPAB_CTAS_PER_SM")
    if not raw:
        _SWAPAB_CTAS_RESOLVED = 0
        return 0
    try:
        v = int(raw)
    except ValueError:
        _SWAPAB_CTAS_RESOLVED = 0
        return 0
    _SWAPAB_CTAS_RESOLVED = v if v in (1, 2) else 0
    return _SWAPAB_CTAS_RESOLVED


def _env_swapab_split() -> int:
    global _SWAPAB_SPLIT_RESOLVED
    if _SWAPAB_SPLIT_RESOLVED is not None:
        return _SWAPAB_SPLIT_RESOLVED
    raw = os.environ.get("FSO_SWAPAB_SPLIT")
    if not raw:
        _SWAPAB_SPLIT_RESOLVED = -1
    else:
        _SWAPAB_SPLIT_RESOLVED = 0 if raw[0] == "0" else 1
    return _SWAPAB_SPLIT_RESOLVED


def _swapab_weight_cache_policy(block_n: int) -> int:
    global _SWAPAB_EVICT_FIRST_RESOLVED
    if _SWAPAB_EVICT_FIRST_RESOLVED is None:
        raw = os.environ.get("FSO_SWAPAB_EVICT_FIRST")
        if raw:
            _SWAPAB_EVICT_FIRST_RESOLVED = 1 if raw[0] != "0" else 0
        else:
            _SWAPAB_EVICT_FIRST_RESOLVED = -1
    if _SWAPAB_EVICT_FIRST_RESOLVED >= 0:
        evict_first = _SWAPAB_EVICT_FIRST_RESOLVED != 0
    else:
        evict_first = block_n <= 32
    return _EVICT_FIRST if evict_first else _EVICT_NORMAL


def _use_swapab_split(p_max: int, inter: int, bn: int, sm_count: int) -> bool:
    forced = _env_swapab_split()
    if forced >= 0:
        return forced == 1 and (sm_count % 2 == 0)
    if _env_swapab_ctas() == 2 or (sm_count % 2 != 0):
        return False
    blocks = (p_max // bn) * (inter // 128)
    return 4 * blocks <= sm_count


def _validate_contig_args(
    op: str,
    a_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    block_val: int,
    *,
    is_swapab: bool,
    gate_up: bool,
    require_p_div: bool = False,
) -> tuple[int, int, int, int, int]:
    if not (a_fp8.is_cuda and a_fp8.dtype == torch.float8_e4m3fn and a_fp8.dim() == 2):
        raise RuntimeError(f"{op}: a_fp8 must be CUDA float8_e4m3fn [P_max, K]")
    if not (w_fp8.is_cuda and w_fp8.dtype == torch.float8_e4m3fn and w_fp8.dim() == 3):
        if gate_up:
            raise RuntimeError(f"{op}: w_fp8 must be CUDA float8_e4m3fn [G, 2I, K] (stacked gate; up)")
        raise RuntimeError(f"{op}: w_fp8 must be CUDA float8_e4m3fn [G, N, K]")
    if not (sa.is_cuda and sa.dtype == torch.float32):
        raise RuntimeError(f"{op}: sa must be CUDA float32")
    if gate_up:
        if not (sw.is_cuda and sw.dtype == torch.float32 and sw.is_contiguous()):
            raise RuntimeError(f"{op}: sw must be contiguous CUDA float32")
    elif not (sw.is_cuda and sw.dtype == torch.float32):
        raise RuntimeError(f"{op}: sw must be CUDA float32")
    if not (sorted_expert_ids.is_cuda and sorted_expert_ids.dtype == torch.int32 and sorted_expert_ids.is_contiguous()):
        raise RuntimeError(f"{op}: sorted_expert_ids must be contiguous CUDA int32 [P_max]")
    if not (a_fp8.is_contiguous() and w_fp8.is_contiguous()):
        raise RuntimeError(f"{op}: a_fp8 / w_fp8 must be contiguous")
    dev = a_fp8.device
    if w_fp8.device != dev or sa.device != dev or sw.device != dev or sorted_expert_ids.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")

    P_max, K = int(a_fp8.shape[0]), int(a_fp8.shape[1])
    G, N = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    bval = int(block_val)
    if int(w_fp8.shape[2]) != K:
        raise RuntimeError(f"{op}: w_fp8 K must match a_fp8")
    if sorted_expert_ids.numel() != P_max:
        raise RuntimeError(f"{op}: sorted_expert_ids must have P_max entries")
    if gate_up:
        if K % 128 != 0:
            raise RuntimeError(f"{op}: K must be a multiple of 128")
        if N % 256 != 0:
            raise RuntimeError(f"{op}: N = 2I must be a multiple of 256")
        if sw.numel() != G * (N // 128) * (K // 128):
            raise RuntimeError(f"{op}: sw must be [G, N/128, K/128]")
    elif K % 128 != 0 or N % 128 != 0:
        raise RuntimeError(f"{op}: N and K must be multiples of 128")

    if is_swapab:
        if bval not in (16, 32, 64):
            raise RuntimeError(f"{op}: block_n must be 16, 32 or 64, got {bval}")
    elif bval != 64:
        raise RuntimeError(f"{op}: supports block_m = 64 only, got {bval}")

    if not gate_up and sw.numel() != G * (N // 128) * (K // 128):
        raise RuntimeError(f"{op}: sw must be [G, N/128, K/128], got {tuple(sw.shape)}")
    _require_sm90_grouped_tma_operands(a_fp8, sa, w_fp8, op)
    if require_p_div and (P_max % bval != 0):
        raise RuntimeError(f"{op}: P_max must be a multiple of block_n={bval}, got {P_max}")
    return G, P_max, N, K, bval


class MoESM90(MoEBase):
    """Hopper sm_90 MoE backend."""

    arch_sfx: ClassVar[str] = "sm90"

    # ------------------------------------------------------------------
    # Glue hooks (sm_90 branches of topk, build_sorted, combine)
    # ------------------------------------------------------------------

    def _topk_reg_suffix(self, num_experts: int) -> str:
        if num_experts <= 128:
            return "_reg128"
        if num_experts <= 256:
            return "_reg256"
        return ""

    def _launch_build_sorted(
        self,
        ids_arg: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        fts_arg: torch.Tensor,
        num_padded_dev: torch.Tensor,
        R: int,
        num_groups: int,
        bm: int,
        p_max: int,
        pdl: int,
    ) -> None:
        E = int(num_groups)
        if R <= 2048:
            self._kernel("moe_build_sorted_sm90")(
                ids_arg,
                sorted_expert_ids,
                fts_arg,
                num_padded_dev,
                R,
                E,
                bm,
                p_max,
                pdl,
            )
            return
        max_warps_smem = max(1, (11520 - E) // (E + 1))
        num_pair_warps = min(32, max(1, _ceil_div(R, 256)), max_warps_smem)
        chunk = (_ceil_div(R, num_pair_warps) + 31) & ~31
        num_blocks = p_max // bm
        self._kernel("moe_build_sorted_private_sm90")(
            ids_arg,
            sorted_expert_ids,
            fts_arg,
            num_padded_dev,
            R,
            E,
            bm,
            num_blocks,
            num_pair_warps,
            chunk,
            pdl,
        )

    def _moe_tuning(self) -> dict:
        return get_tuning_table(9)["families"]["moe_grouped"]

    def _launch_combine(
        self,
        dn: torch.Tensor,
        slot_of_flat: torch.Tensor,
        topk_w: torch.Tensor,
        out: torch.Tensor,
        bias: torch.Tensor | None,
        bscale_arg: torch.Tensor,
        M: int,
        topk: int,
        H: int,
        total_items: int,
        has_bias: bool,
        has_bias_scale: bool,
        pdl: int,
    ) -> None:
        if total_items <= 0 or M <= 0 or H <= 0:
            return
        ctas = _ceil_div(total_items, 128)
        wave = max(1, self.ctx.sm_count) * 8
        grid_x = ctas if ctas <= wave * 16 else min(ctas, wave * 4)
        hv_mul, hv_slo, hv_shi = fast_divmod_u32_params(H // 8)
        dn_u32 = dn.view(-1).view(torch.uint32)
        out_u32 = out.view(-1).view(torch.uint32)
        bias_u32 = bias.view(-1).view(torch.uint32) if has_bias else out_u32
        self._kernel("moe_combine_sm90")(
            dn_u32,
            slot_of_flat.reshape(-1),
            topk_w.reshape(-1),
            out_u32,
            bias_u32,
            bscale_arg,
            M,
            topk,
            H,
            hv_mul,
            hv_slo,
            hv_shi,
            1 if has_bias else 0,
            1 if has_bias_scale else 0,
            grid_x,
            pdl,
        )

    # ------------------------------------------------------------------
    # 7 Hopper Grouped Block-FP8 GEMMs
    # ------------------------------------------------------------------

    def linear_fp8_grouped_masked(
        self,
        a_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sa: torch.Tensor,
        sw: torch.Tensor,
        masked_m: torch.Tensor,
        expected_m: int,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_fp8_grouped_masked"
        if not (a_fp8.is_cuda and a_fp8.dtype == torch.float8_e4m3fn and a_fp8.dim() == 3):
            raise RuntimeError(f"{op}: a_fp8 must be CUDA float8_e4m3fn [G, m_cap, K]")
        if not (w_fp8.is_cuda and w_fp8.dtype == torch.float8_e4m3fn and w_fp8.dim() == 3):
            raise RuntimeError(f"{op}: w_fp8 must be CUDA float8_e4m3fn [G, N, K]")
        if not (sa.is_cuda and sa.dtype == torch.float32):
            raise RuntimeError(f"{op}: sa must be CUDA float32")
        if not (sw.is_cuda and sw.dtype == torch.float32):
            raise RuntimeError(f"{op}: sw must be CUDA float32")
        if not (masked_m.is_cuda and masked_m.dtype == torch.int32 and masked_m.is_contiguous()):
            raise RuntimeError(f"{op}: masked_m must be contiguous CUDA int32 [G]")
        if not (a_fp8.is_contiguous() and w_fp8.is_contiguous()):
            raise RuntimeError(f"{op}: a_fp8 / w_fp8 must be contiguous")
        dev = a_fp8.device
        if w_fp8.device != dev or sa.device != dev or sw.device != dev or masked_m.device != dev:
            raise RuntimeError(f"{op}: all tensors must be on {dev}")

        G, m_cap, K = int(a_fp8.shape[0]), int(a_fp8.shape[1]), int(a_fp8.shape[2])
        N = int(w_fp8.shape[1])
        if int(w_fp8.shape[0]) != G or int(w_fp8.shape[2]) != K:
            raise RuntimeError(f"{op}: w_fp8 shape must match a_fp8")
        if masked_m.numel() != G:
            raise RuntimeError(f"{op}: masked_m must have G entries")
        if K % 128 != 0 or N % 128 != 0:
            raise RuntimeError(f"{op}: N and K must be multiples of 128")
        if int(expected_m) < 1:
            raise RuntimeError(f"{op}: expected_m must be >= 1")
        kb = K // 128
        if sa.numel() != G * kb * m_cap:
            raise RuntimeError(f"{op}: sa must be [G, K/128, m_cap] ({G * kb * m_cap} elems), got {tuple(sa.shape)}")
        if sa.dim() == 3 and (int(sa.shape[0]) != G or int(sa.shape[1]) != kb or int(sa.shape[2]) != m_cap):
            raise RuntimeError(f"{op}: 3D sa must have shape ({G}, {kb}, {m_cap}), got {tuple(sa.shape)}")
        if sw.numel() != G * (N // 128) * kb:
            raise RuntimeError(f"{op}: sw must be [G, N/128, K/128], got {tuple(sw.shape)}")
        _require_sm90_grouped_tma_operands(a_fp8, sa, w_fp8, op)

        y = torch.empty((G, m_cap, N), dtype=torch.bfloat16, device=a_fp8.device)
        if G == 0 or m_cap == 0 or N == 0:
            return y
        if K == 0:
            y.zero_()
            return y

        m_cfg = self._moe_tuning()
        decode_m_gate = int(m_cfg.get("decode_m_gate", 64))
        group_block = int(m_cfg.get("group_block", 16))
        pdl = self._pdl_flag()

        use_bm64 = int(expected_m) <= decode_m_gate
        bm = 64 if use_bm64 else 128
        bn = 128
        kname = "moe_grouped_masked_64x128_s8_sm90" if use_bm64 else "moe_grouped_masked_128x128_s5_sm90"
        tiles_m = _ceil_div(m_cap, bm)
        tiles_n = N // bn
        max_blocks = G * tiles_m * tiles_n
        grid_x = max(1, min(self.ctx.sm_count, max_blocks))
        swz = _swizzle_n16_params(tiles_m, tiles_n, group_block)

        with device_guard(a_fp8.device):
            self._kernel(kname)(
                a_fp8.permute(1, 2, 0),
                w_fp8.view(G * N, K),
                sa.contiguous().view(-1),
                sw.contiguous().view(-1),
                masked_m.view(-1),
                y.permute(1, 2, 0),
                G, m_cap, N, K, grid_x,
                *swz,
                pdl,
            )
        return y

    def linear_fp8_grouped_contiguous(
        self,
        a_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sa: torch.Tensor,
        sw: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        block_m: int,
        expected_m: int,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_fp8_grouped_contiguous"
        G, P_max, N, K, _ = _validate_contig_args(
            op, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m,
            is_swapab=False, gate_up=False,
        )

        y = _sm90_out_or_empty(out, (P_max, N), torch.bfloat16, a_fp8, "linear_fp8_grouped_contiguous", "out")
        require_tma_store_aligned(y, op, "out")
        if P_max == 0 or G == 0 or N == 0:
            return y
        if K == 0:
            y.zero_()
            return y

        m_cfg = self._moe_tuning()
        pdl = self._pdl_flag()
        sfa_ld = _align_up4(P_max)
        kb = K // 128
        sa_col = _sm90_sa_col(sa, sfa_ld, kb, op)
        bn = 128
        tiles_m = _ceil_div(P_max, 64)
        tiles_n = N // bn
        total_blocks = tiles_m * tiles_n
        grid_x = max(1, min(self.ctx.sm_count, total_blocks))
        swz = _swizzle_n16_params(tiles_m, tiles_n, int(m_cfg.get("group_block", 16)))

        with device_guard(a_fp8.device):
            self._kernel("moe_grouped_contig_64x128_s8_sm90")(
                a_fp8,
                w_fp8.view(G * N, K),
                sa_col,
                sw.contiguous().view(-1),
                sorted_expert_ids.view(-1),
                y,
                G, P_max, N, K, grid_x,
                *swz,
                pdl,
            )
        return y

    def linear_fp8_grouped_contiguous_2wg(
        self,
        a_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sa: torch.Tensor,
        sw: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        block_m: int,
        expected_m: int,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_fp8_grouped_contiguous_2wg"
        G, P_max, N, K, _ = _validate_contig_args(
            op, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m,
            is_swapab=False, gate_up=True,
        )
        y = torch.empty((P_max, N), dtype=torch.bfloat16, device=a_fp8.device)
        if P_max == 0 or G == 0 or N == 0:
            return y
        if K == 0:
            y.zero_()
            return y

        m_cfg = self._moe_tuning()
        pdl = self._pdl_flag()
        inter = N // 2
        sfa_ld = _align_up4(P_max)
        kb = K // 128
        sa_col = _sm90_sa_col(sa, sfa_ld, kb, op)
        tiles_m = _ceil_div(P_max, 64)
        n_blocks = inter // 128
        total_blocks = tiles_m * n_blocks
        grid_x = max(1, min(self.ctx.sm_count, total_blocks))
        swz = _swizzle_n16_params(tiles_m, n_blocks, int(m_cfg.get("group_block", 16)))

        with device_guard(a_fp8.device):
            self._kernel("moe_contig_2wg_64x128_s4_sm90")(
                a_fp8,
                w_fp8.view(G * N, K),
                sa_col,
                sw.view(-1),
                sorted_expert_ids.view(-1),
                y,
                dummy_f32(a_fp8.device),
                P_max, inter, K, sfa_ld, grid_x,
                *swz,
                pdl,
            )
        return y

    def linear_fp8_grouped_contiguous_swiglu(
        self,
        a_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sa: torch.Tensor,
        sw: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        block_m: int,
        expected_m: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = "fish_scales_ops::linear_fp8_grouped_contiguous_swiglu"
        G, P_max, N, K, _ = _validate_contig_args(
            op, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m,
            is_swapab=False, gate_up=True,
        )
        inter = N // 2
        sfa_ld = _align_up4(P_max)
        kb = K // 128
        if sa.numel() < kb * sfa_ld:
            raise RuntimeError(f"{op}: sa must be [K/128, align4(P_max)]")

        dq = torch.empty((P_max, inter), dtype=torch.float8_e4m3fn, device=a_fp8.device)
        sd = torch.empty((inter // 128, sfa_ld), dtype=torch.float32, device=a_fp8.device)
        if P_max == 0 or G == 0 or N == 0:
            return dq, sd
        if K == 0:
            dq.zero_()
            sd.fill_(1e-10 / 448.0)
            return dq, sd

        m_cfg = self._moe_tuning()
        pdl = self._pdl_flag()
        sa_col = _sm90_sa_col(sa, sfa_ld, kb, op)
        tiles_m = _ceil_div(P_max, 64)
        n_blocks = inter // 128
        total_blocks = tiles_m * n_blocks
        grid_x = max(1, min(self.ctx.sm_count, total_blocks))
        swz = _swizzle_n16_params(tiles_m, n_blocks, int(m_cfg.get("group_block", 16)))

        with device_guard(a_fp8.device):
            self._kernel("moe_contig_2wg_swiglu_64x128_s5_sm90")(
                a_fp8,
                w_fp8.view(G * N, K),
                sa_col,
                sw.view(-1),
                sorted_expert_ids.view(-1),
                dq,
                sd.view(-1),
                P_max, inter, K, sfa_ld, grid_x,
                *swz,
                pdl,
            )
        return dq, sd

    def linear_fp8_grouped_contiguous_swapab(
        self,
        a_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sa: torch.Tensor,
        sw: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        block_n: int,
        expected_m: int,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_fp8_grouped_contiguous_swapab"
        G, P_max, N, K, bn = _validate_contig_args(
            op, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n,
            is_swapab=True, gate_up=False,
        )

        y = _sm90_out_or_empty(out, (P_max, N), torch.bfloat16, a_fp8, "linear_fp8_grouped_contiguous_swapab", "out")
        require_tma_store_aligned(y, op, "out")
        if P_max == 0 or G == 0 or N == 0:
            return y
        if K == 0:
            y.zero_()
            return y

        sfa_ld = _align_up4(P_max)
        kb = K // 128
        sa_col = _sm90_sa_col(sa, sfa_ld, kb, op)
        tiles_n = _ceil_div(P_max, bn)
        tiles_m = N // 128
        total_blocks = tiles_n * tiles_m

        forced_ctas = _env_swapab_ctas()
        if forced_ctas == 1:
            ctas = 1
        elif forced_ctas == 2:
            ctas = 2 if (bn, 2) in _SWAPAB_KERNELS else 1
        else:
            ctas = 2 if ((bn, 2) in _SWAPAB_KERNELS and total_blocks > 2 * self.ctx.sm_count) else 1

        m_cfg = self._moe_tuning()
        pdl = self._pdl_flag()
        kname = _SWAPAB_KERNELS[(bn, ctas)]
        grid_x = max(1, min(self.ctx.sm_count * ctas, total_blocks))
        swz = _swizzle_n16_params(tiles_n, tiles_m, int(m_cfg.get("group_block", 16)))
        w_policy = _swapab_weight_cache_policy(bn)

        with device_guard(a_fp8.device):
            self._kernel(kname)(
                w_fp8.view(G * N, K),
                a_fp8,
                sw.contiguous().view(-1),
                sa_col,
                sorted_expert_ids.view(-1),
                y,
                P_max, N, K, grid_x,
                *swz,
                w_policy,
                pdl,
            )
        return y

    def linear_fp8_grouped_contiguous_swapab_pair(
        self,
        a_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sa: torch.Tensor,
        sw: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        block_n: int,
        expected_m: int,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_fp8_grouped_contiguous_swapab_pair"
        G, P_max, N, K, bn = _validate_contig_args(
            op, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n,
            is_swapab=True, gate_up=True, require_p_div=False,
        )
        y = torch.empty((P_max, N), dtype=torch.bfloat16, device=a_fp8.device)
        if P_max == 0 or G == 0 or N == 0:
            return y
        if K == 0:
            y.zero_()
            return y

        m_cfg = self._moe_tuning()
        pdl = self._pdl_flag()
        inter = N // 2
        sfa_ld = _align_up4(P_max)
        kb = K // 128
        sa_col = _sm90_sa_col(sa, sfa_ld, kb, op)
        tiles_n = _ceil_div(P_max, bn)
        n_blocks = inter // 128
        total_blocks = tiles_n * n_blocks
        grid_x = max(1, min(self.ctx.sm_count, total_blocks))
        swz = _swizzle_n16_params(tiles_n, n_blocks, int(m_cfg.get("group_block", 16)))
        w_policy = _swapab_weight_cache_policy(bn)

        with device_guard(a_fp8.device):
            self._kernel(_SWAPAB_PAIR_KERNELS[bn])(
                w_fp8.view(G * N, K),
                a_fp8,
                sw.view(-1),
                sa_col,
                sorted_expert_ids.view(-1),
                y,
                dummy_f32(a_fp8.device),
                P_max, inter, K, sfa_ld, grid_x,
                *swz,
                w_policy,
                pdl,
            )
        return y

    def linear_fp8_grouped_contiguous_swapab_swiglu(
        self,
        a_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sa: torch.Tensor,
        sw: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        block_n: int,
        expected_m: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = "fish_scales_ops::linear_fp8_grouped_contiguous_swapab_swiglu"
        G, P_max, N, K, bn = _validate_contig_args(
            op, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n,
            is_swapab=True, gate_up=True, require_p_div=True,
        )
        inter = N // 2
        sfa_ld = _align_up4(P_max)
        kb = K // 128
        if sa.numel() < kb * sfa_ld:
            raise RuntimeError(f"{op}: sa must be [K/128, align4(P_max)]")

        dq = torch.empty((P_max, inter), dtype=torch.float8_e4m3fn, device=a_fp8.device)
        sd = torch.empty((inter // 128, sfa_ld), dtype=torch.float32, device=a_fp8.device)
        if P_max == 0 or G == 0 or N == 0:
            return dq, sd
        if K == 0:
            dq.zero_()
            sd.fill_(1e-10 / 448.0)
            return dq, sd

        m_cfg = self._moe_tuning()
        pdl = self._pdl_flag()
        sa_col = _sm90_sa_col(sa, sfa_ld, kb, op)
        tiles_n = P_max // bn
        n_blocks = inter // 128
        total_blocks = tiles_n * n_blocks
        swz = _swizzle_n16_params(tiles_n, n_blocks, int(m_cfg.get("group_block", 16)))
        w_policy = _swapab_weight_cache_policy(bn)

        if _use_swapab_split(P_max, inter, bn, self.ctx.sm_count):
            num_clusters = max(1, min(self.ctx.sm_count // 2, total_blocks))
            grid_x = 2 * num_clusters
            kname = _SWAPAB_SPLIT_KERNELS[bn]
        else:
            forced_ctas = _env_swapab_ctas()
            ctas = 2 if (forced_ctas == 2 and (bn, 2) in _SWAPAB_SWIGLU_KERNELS) else 1
            kname = _SWAPAB_SWIGLU_KERNELS[(bn, ctas)]
            grid_x = max(1, min(self.ctx.sm_count * ctas, total_blocks))

        with device_guard(a_fp8.device):
            self._kernel(kname)(
                w_fp8.view(G * N, K),
                a_fp8,
                sw.view(-1),
                sa_col,
                sorted_expert_ids.view(-1),
                dq,
                sd.view(-1),
                P_max, inter, K, sfa_ld, grid_x,
                *swz,
                w_policy,
                pdl,
            )
        return dq, sd


def linear_fp8_grouped_masked_sm90(ctx: DeviceContext, a_fp8, w_fp8, sa, sw, masked_m, expected_m):
    return MoESM90(ctx).linear_fp8_grouped_masked(a_fp8, w_fp8, sa, sw, masked_m, expected_m)


def linear_fp8_grouped_contiguous_sm90(ctx: DeviceContext, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m, out=None):
    return MoESM90(ctx).linear_fp8_grouped_contiguous(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m, out=out)


def linear_fp8_grouped_contiguous_2wg_sm90(ctx: DeviceContext, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m):
    return MoESM90(ctx).linear_fp8_grouped_contiguous_2wg(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m)


def linear_fp8_grouped_contiguous_swiglu_sm90(ctx: DeviceContext, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m):
    return MoESM90(ctx).linear_fp8_grouped_contiguous_swiglu(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m)


def linear_fp8_grouped_contiguous_swapab_sm90(ctx: DeviceContext, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m, out=None):
    return MoESM90(ctx).linear_fp8_grouped_contiguous_swapab(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m, out=out)


def linear_fp8_grouped_contiguous_swapab_pair_sm90(ctx: DeviceContext, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m):
    return MoESM90(ctx).linear_fp8_grouped_contiguous_swapab_pair(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m)


def linear_fp8_grouped_contiguous_swapab_swiglu_sm90(ctx: DeviceContext, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m):
    return MoESM90(ctx).linear_fp8_grouped_contiguous_swapab_swiglu(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m)
