"""Isolated sm_90 (H200) MoE Grouped Block-Scale FP8 GEMM launchers & router.

Strictly separate from sm_120 MoE paths. Implements all 7 sm_90 grouped FP8
custom ops via offline-compiled AOT TVM-FFI cubins under `_lib/sm90a/`:
  1. linear_fp8_grouped_masked
  2. linear_fp8_grouped_contiguous
  3. linear_fp8_grouped_contiguous_2wg
  4. linear_fp8_grouped_contiguous_swiglu
  5. linear_fp8_grouped_contiguous_swapab
  6. linear_fp8_grouped_contiguous_swapab_pair
  7. linear_fp8_grouped_contiguous_swapab_swiglu

Zero host-device synchronizations (100% CUDA-Graph capture safe from first call)
and zero extra intermediate allocations beyond the exact 0.3.0 transient budget.
"""
from __future__ import annotations

import os
from typing import Optional

import torch

from .._core.device_ctx import DeviceContext, device_guard
from .._core.fast_divmod import fast_divmod_u32_params
from .._core.loader import get_kernel
from ._align import require_tma_aligned, require_tma_store_aligned

_EVICT_NORMAL = 0x1000000000000000
_EVICT_FIRST = 0x12F0000000000000

_KERNEL_CACHE: dict[str, object] = {}
_DUMMY_F32_CACHE: dict[int, torch.Tensor] = {}


def _cached_kernel(name: str):
    fn = _KERNEL_CACHE.get(name)
    if fn is None:
        fn = get_kernel(name, arch_major=9)
        _KERNEL_CACHE[name] = fn
    return fn


def _dummy_f32(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _DUMMY_F32_CACHE.get(idx)
    if t is not None:
        return t
    with device_guard(device):
        if torch.cuda.is_current_stream_capturing():
            return torch.empty((1,), dtype=torch.float32, device=device)
        t = torch.empty((1,), dtype=torch.float32, device=device)
    _DUMMY_F32_CACHE[idx] = t
    return t


def _align_up4(x: int) -> int:
    return (x + 3) // 4 * 4


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _swizzle_n16_params(num_major: int, num_minor: int) -> tuple[int, int, int, int, int, int, int, int]:
    """Host fast-divmod parameters for DeepGEMM kNumNBlocksPerGroup = 16 rasterization."""
    swz = min(16, num_minor)
    grp_blocks = num_major * swz
    grp_mul, grp_sh1, grp_sh2 = fast_divmod_u32_params(grp_blocks)
    rem = num_minor % 16
    last_n = rem if rem != 0 else 16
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


def _env_swapab_ctas() -> int:
    raw = os.environ.get("FSO_SWAPAB_CTAS_PER_SM")
    if not raw:
        return 0
    try:
        v = int(raw)
    except ValueError:
        return 0
    return v if v in (1, 2) else 0


def _env_swapab_split() -> int:
    raw = os.environ.get("FSO_SWAPAB_SPLIT")
    if not raw:
        return -1
    return 0 if raw[0] == "0" else 1


def _swapab_weight_cache_policy(block_n: int) -> int:
    raw = os.environ.get("FSO_SWAPAB_EVICT_FIRST")
    if raw:
        evict_first = raw[0] != "0"
    else:
        evict_first = block_n <= 32
    return _EVICT_FIRST if evict_first else _EVICT_NORMAL


# -----------------------------------------------------------------------------
# 1. linear_fp8_grouped_masked (GroupedMasked, 3D TMA)
# -----------------------------------------------------------------------------

def linear_fp8_grouped_masked_sm90(
    ctx: DeviceContext,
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

    use_bm64 = int(expected_m) <= 64
    bm = 64 if use_bm64 else 128
    bn = 128
    kname = "moe_grouped_masked_64x128_s8_sm90" if use_bm64 else "moe_grouped_masked_128x128_s5_sm90"
    tiles_m = _ceil_div(m_cap, bm)
    tiles_n = N // bn
    max_blocks = G * tiles_m * tiles_n
    grid_x = max(1, min(ctx.sm_count, max_blocks))
    swz = _swizzle_n16_params(tiles_m, tiles_n)

    with device_guard(a_fp8.device):
        _cached_kernel(kname)(
            a_fp8.permute(1, 2, 0),
            w_fp8.view(G * N, K),
            sa.contiguous().view(-1),
            sw.contiguous().view(-1),
            masked_m.view(-1),
            y.permute(1, 2, 0),
            G, m_cap, N, K, grid_x,
            *swz,
        )
    return y


# -----------------------------------------------------------------------------
# 2. linear_fp8_grouped_contiguous (GroupedContiguous, BM=64)
# -----------------------------------------------------------------------------

def linear_fp8_grouped_contiguous_sm90(
    ctx: DeviceContext,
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
    if not (a_fp8.is_cuda and a_fp8.dtype == torch.float8_e4m3fn and a_fp8.dim() == 2):
        raise RuntimeError(f"{op}: a_fp8 must be CUDA float8_e4m3fn [P_max, K]")
    if not (w_fp8.is_cuda and w_fp8.dtype == torch.float8_e4m3fn and w_fp8.dim() == 3):
        raise RuntimeError(f"{op}: w_fp8 must be CUDA float8_e4m3fn [G, N, K]")
    if not (sa.is_cuda and sa.dtype == torch.float32):
        raise RuntimeError(f"{op}: sa must be CUDA float32")
    if not (sw.is_cuda and sw.dtype == torch.float32):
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
    if int(w_fp8.shape[2]) != K:
        raise RuntimeError(f"{op}: w_fp8 K must match a_fp8")
    if sorted_expert_ids.numel() != P_max:
        raise RuntimeError(f"{op}: sorted_expert_ids must have P_max entries")
    if K % 128 != 0 or N % 128 != 0:
        raise RuntimeError(f"{op}: N and K must be multiples of 128")
    if int(block_m) != 64:
        raise RuntimeError(f"{op}: supports block_m = 64 only, got {block_m}")
    if sw.numel() != G * (N // 128) * (K // 128):
        raise RuntimeError(f"{op}: sw must be [G, N/128, K/128], got {tuple(sw.shape)}")
    _require_sm90_grouped_tma_operands(a_fp8, sa, w_fp8, op)

    y = _sm90_out_or_empty(out, (P_max, N), torch.bfloat16, a_fp8, "linear_fp8_grouped_contiguous", "out")
    require_tma_store_aligned(y, op, "out")
    if P_max == 0 or G == 0 or N == 0:
        return y
    if K == 0:
        y.zero_()
        return y

    sfa_ld = _align_up4(P_max)
    kb = K // 128
    sa_col = _sm90_sa_col(sa, sfa_ld, kb, op)
    bn = 128
    tiles_m = _ceil_div(P_max, 64)
    tiles_n = N // bn
    total_blocks = tiles_m * tiles_n
    grid_x = max(1, min(ctx.sm_count, total_blocks))
    swz = _swizzle_n16_params(tiles_m, tiles_n)

    with device_guard(a_fp8.device):
        _cached_kernel("moe_grouped_contig_64x128_s8_sm90")(
            a_fp8,
            w_fp8.view(G * N, K),
            sa_col,
            sw.contiguous().view(-1),
            sorted_expert_ids.view(-1),
            y,
            G, P_max, N, K, grid_x,
            *swz,
        )
    return y


# -----------------------------------------------------------------------------
# 3 & 4. linear_fp8_grouped_contiguous_2wg & _swiglu (2-WG FC1, BM=64)
# -----------------------------------------------------------------------------

def _validate_2wg_args(op: str, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m: int):
    if not (a_fp8.is_cuda and a_fp8.dtype == torch.float8_e4m3fn and a_fp8.dim() == 2):
        raise RuntimeError(f"{op}: a_fp8 must be CUDA float8_e4m3fn [P_max, K]")
    if not (w_fp8.is_cuda and w_fp8.dtype == torch.float8_e4m3fn and w_fp8.dim() == 3):
        raise RuntimeError(f"{op}: w_fp8 must be CUDA float8_e4m3fn [G, 2I, K] (stacked gate; up)")
    if not (sa.is_cuda and sa.dtype == torch.float32):
        raise RuntimeError(f"{op}: sa must be CUDA float32")
    if not (sw.is_cuda and sw.dtype == torch.float32 and sw.is_contiguous()):
        raise RuntimeError(f"{op}: sw must be contiguous CUDA float32")
    if not (sorted_expert_ids.is_cuda and sorted_expert_ids.dtype == torch.int32 and sorted_expert_ids.is_contiguous()):
        raise RuntimeError(f"{op}: sorted_expert_ids must be contiguous CUDA int32 [P_max]")
    if not (a_fp8.is_contiguous() and w_fp8.is_contiguous()):
        raise RuntimeError(f"{op}: a_fp8 / w_fp8 must be contiguous")
    dev = a_fp8.device
    if w_fp8.device != dev or sa.device != dev or sw.device != dev or sorted_expert_ids.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")
    P_max, K = int(a_fp8.shape[0]), int(a_fp8.shape[1])
    G, N = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    if int(w_fp8.shape[2]) != K:
        raise RuntimeError(f"{op}: w_fp8 K must match a_fp8")
    if sorted_expert_ids.numel() != P_max:
        raise RuntimeError(f"{op}: sorted_expert_ids must have P_max entries")
    if K % 128 != 0:
        raise RuntimeError(f"{op}: K must be a multiple of 128")
    if N % 256 != 0:
        raise RuntimeError(f"{op}: N = 2I must be a multiple of 256")
    if sw.numel() != G * (N // 128) * (K // 128):
        raise RuntimeError(f"{op}: sw must be [G, N/128, K/128]")
    if int(block_m) != 64:
        raise RuntimeError(f"{op}: supports block_m = 64 only, got {block_m}")
    _require_sm90_grouped_tma_operands(a_fp8, sa, w_fp8, op)
    return G, P_max, N, K


def linear_fp8_grouped_contiguous_2wg_sm90(
    ctx: DeviceContext,
    a_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    block_m: int,
    expected_m: int,
) -> torch.Tensor:
    op = "fish_scales_ops::linear_fp8_grouped_contiguous_2wg"
    G, P_max, N, K = _validate_2wg_args(op, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m)
    y = torch.empty((P_max, N), dtype=torch.bfloat16, device=a_fp8.device)
    if P_max == 0 or G == 0 or N == 0:
        return y
    if K == 0:
        y.zero_()
        return y

    inter = N // 2
    sfa_ld = _align_up4(P_max)
    kb = K // 128
    sa_col = _sm90_sa_col(sa, sfa_ld, kb, op)
    tiles_m = _ceil_div(P_max, 64)
    n_blocks = inter // 128
    total_blocks = tiles_m * n_blocks
    grid_x = max(1, min(ctx.sm_count, total_blocks))
    swz = _swizzle_n16_params(tiles_m, n_blocks)

    with device_guard(a_fp8.device):
        _cached_kernel("moe_contig_2wg_64x128_s4_sm90")(
            a_fp8,
            w_fp8.view(G * N, K),
            sa_col,
            sw.view(-1),
            sorted_expert_ids.view(-1),
            y,
            _dummy_f32(a_fp8.device),
            P_max, inter, K, sfa_ld, grid_x,
            *swz,
        )
    return y


def linear_fp8_grouped_contiguous_swiglu_sm90(
    ctx: DeviceContext,
    a_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    block_m: int,
    expected_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    op = "fish_scales_ops::linear_fp8_grouped_contiguous_swiglu"
    G, P_max, N, K = _validate_2wg_args(op, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m)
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

    sa_col = _sm90_sa_col(sa, sfa_ld, kb, op)
    tiles_m = _ceil_div(P_max, 64)
    n_blocks = inter // 128
    total_blocks = tiles_m * n_blocks
    grid_x = max(1, min(ctx.sm_count, total_blocks))
    swz = _swizzle_n16_params(tiles_m, n_blocks)

    with device_guard(a_fp8.device):
        _cached_kernel("moe_contig_2wg_swiglu_64x128_s5_sm90")(
            a_fp8,
            w_fp8.view(G * N, K),
            sa_col,
            sw.view(-1),
            sorted_expert_ids.view(-1),
            dq,
            sd.view(-1),
            P_max, inter, K, sfa_ld, grid_x,
            *swz,
        )
    return dq, sd


# -----------------------------------------------------------------------------
# 5. linear_fp8_grouped_contiguous_swapab (Swap-AB, 1-CTA & 2-CTA/SM)
# -----------------------------------------------------------------------------

_SWAPAB_KERNELS: dict[tuple[int, int], str] = {
    (16, 1): "moe_contig_swapab_128x16_s8_c1_sm90",
    (16, 2): "moe_contig_swapab_128x16_s4_c2_sm90",
    (32, 1): "moe_contig_swapab_128x32_s7_c1_sm90",
    (32, 2): "moe_contig_swapab_128x32_s4_c2_sm90",
    (64, 1): "moe_contig_swapab_128x64_s8_c1_sm90",
}


def linear_fp8_grouped_contiguous_swapab_sm90(
    ctx: DeviceContext,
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
    if not (a_fp8.is_cuda and a_fp8.dtype == torch.float8_e4m3fn and a_fp8.dim() == 2):
        raise RuntimeError(f"{op}: a_fp8 must be CUDA float8_e4m3fn [P_max, K]")
    if not (w_fp8.is_cuda and w_fp8.dtype == torch.float8_e4m3fn and w_fp8.dim() == 3):
        raise RuntimeError(f"{op}: w_fp8 must be CUDA float8_e4m3fn [G, N, K]")
    if not (sa.is_cuda and sa.dtype == torch.float32):
        raise RuntimeError(f"{op}: sa must be CUDA float32")
    if not (sw.is_cuda and sw.dtype == torch.float32):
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
    bn = int(block_n)
    if int(w_fp8.shape[2]) != K:
        raise RuntimeError(f"{op}: w_fp8 K must match a_fp8")
    if sorted_expert_ids.numel() != P_max:
        raise RuntimeError(f"{op}: sorted_expert_ids must have P_max entries")
    if K % 128 != 0 or N % 128 != 0:
        raise RuntimeError(f"{op}: N and K must be multiples of 128")
    if bn not in (16, 32, 64):
        raise RuntimeError(f"{op}: block_n must be 16, 32 or 64, got {bn}")
    if sw.numel() != G * (N // 128) * (K // 128):
        raise RuntimeError(f"{op}: sw must be [G, N/128, K/128], got {tuple(sw.shape)}")
    _require_sm90_grouped_tma_operands(a_fp8, sa, w_fp8, op)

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
        ctas = 2 if ((bn, 2) in _SWAPAB_KERNELS and total_blocks > 2 * ctx.sm_count) else 1

    kname = _SWAPAB_KERNELS[(bn, ctas)]
    grid_x = max(1, min(ctx.sm_count * ctas, total_blocks))
    swz = _swizzle_n16_params(tiles_n, tiles_m)
    w_policy = _swapab_weight_cache_policy(bn)

    with device_guard(a_fp8.device):
        _cached_kernel(kname)(
            w_fp8.view(G * N, K),
            a_fp8,
            sw.contiguous().view(-1),
            sa_col,
            sorted_expert_ids.view(-1),
            y,
            P_max, N, K, grid_x,
            *swz,
            w_policy,
        )
    return y


# -----------------------------------------------------------------------------
# 6 & 7. linear_fp8_grouped_contiguous_swapab_pair & _swiglu (+ cluster-split)
# -----------------------------------------------------------------------------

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


def _validate_swapab_gateup_args(op: str, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n: int, require_p_div: bool):
    if not (a_fp8.is_cuda and a_fp8.dtype == torch.float8_e4m3fn and a_fp8.dim() == 2):
        raise RuntimeError(f"{op}: a_fp8 must be CUDA float8_e4m3fn [P_max, K]")
    if not (w_fp8.is_cuda and w_fp8.dtype == torch.float8_e4m3fn and w_fp8.dim() == 3):
        raise RuntimeError(f"{op}: w_fp8 must be CUDA float8_e4m3fn [G, 2I, K] (stacked gate; up)")
    if not (sa.is_cuda and sa.dtype == torch.float32):
        raise RuntimeError(f"{op}: sa must be CUDA float32")
    if not (sw.is_cuda and sw.dtype == torch.float32 and sw.is_contiguous()):
        raise RuntimeError(f"{op}: sw must be contiguous CUDA float32")
    if not (sorted_expert_ids.is_cuda and sorted_expert_ids.dtype == torch.int32 and sorted_expert_ids.is_contiguous()):
        raise RuntimeError(f"{op}: sorted_expert_ids must be contiguous CUDA int32 [P_max]")
    if not (a_fp8.is_contiguous() and w_fp8.is_contiguous()):
        raise RuntimeError(f"{op}: a_fp8 / w_fp8 must be contiguous")
    dev = a_fp8.device
    if w_fp8.device != dev or sa.device != dev or sw.device != dev or sorted_expert_ids.device != dev:
        raise RuntimeError(f"{op}: all tensors must be on {dev}")

    P_max, K = int(a_fp8.shape[0]), int(a_fp8.shape[1])
    G, N = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    bn = int(block_n)
    if int(w_fp8.shape[2]) != K:
        raise RuntimeError(f"{op}: w_fp8 K must match a_fp8")
    if sorted_expert_ids.numel() != P_max:
        raise RuntimeError(f"{op}: sorted_expert_ids must have P_max entries")
    if K % 128 != 0:
        raise RuntimeError(f"{op}: K must be a multiple of 128")
    if N % 256 != 0:
        raise RuntimeError(f"{op}: N = 2I must be a multiple of 256")
    if sw.numel() != G * (N // 128) * (K // 128):
        raise RuntimeError(f"{op}: sw must be [G, N/128, K/128]")
    if bn not in (16, 32, 64):
        raise RuntimeError(f"{op}: block_n must be 16, 32 or 64, got {bn}")
    _require_sm90_grouped_tma_operands(a_fp8, sa, w_fp8, op)
    if require_p_div and (P_max % bn != 0):
        raise RuntimeError(f"{op}: P_max must be a multiple of block_n={bn}, got {P_max}")
    return G, P_max, N, K, bn


def linear_fp8_grouped_contiguous_swapab_pair_sm90(
    ctx: DeviceContext,
    a_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    block_n: int,
    expected_m: int,
) -> torch.Tensor:
    op = "fish_scales_ops::linear_fp8_grouped_contiguous_swapab_pair"
    G, P_max, N, K, bn = _validate_swapab_gateup_args(
        op, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, require_p_div=False
    )
    y = torch.empty((P_max, N), dtype=torch.bfloat16, device=a_fp8.device)
    if P_max == 0 or G == 0 or N == 0:
        return y
    if K == 0:
        y.zero_()
        return y

    inter = N // 2
    sfa_ld = _align_up4(P_max)
    kb = K // 128
    sa_col = _sm90_sa_col(sa, sfa_ld, kb, op)
    tiles_n = _ceil_div(P_max, bn)
    n_blocks = inter // 128
    total_blocks = tiles_n * n_blocks
    grid_x = max(1, min(ctx.sm_count, total_blocks))
    swz = _swizzle_n16_params(tiles_n, n_blocks)
    w_policy = _swapab_weight_cache_policy(bn)

    with device_guard(a_fp8.device):
        _cached_kernel(_SWAPAB_PAIR_KERNELS[bn])(
            w_fp8.view(G * N, K),
            a_fp8,
            sw.view(-1),
            sa_col,
            sorted_expert_ids.view(-1),
            y,
            _dummy_f32(a_fp8.device),
            P_max, inter, K, sfa_ld, grid_x,
            *swz,
            w_policy,
        )
    return y


def _use_swapab_split(p_max: int, inter: int, bn: int, sm_count: int) -> bool:
    forced = _env_swapab_split()
    if forced >= 0:
        return forced == 1 and (sm_count % 2 == 0)
    if _env_swapab_ctas() == 2 or (sm_count % 2 != 0):
        return False
    blocks = (p_max // bn) * (inter // 128)
    return 4 * blocks <= sm_count


def linear_fp8_grouped_contiguous_swapab_swiglu_sm90(
    ctx: DeviceContext,
    a_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    block_n: int,
    expected_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    op = "fish_scales_ops::linear_fp8_grouped_contiguous_swapab_swiglu"
    G, P_max, N, K, bn = _validate_swapab_gateup_args(
        op, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, require_p_div=True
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

    sa_col = _sm90_sa_col(sa, sfa_ld, kb, op)
    tiles_n = P_max // bn
    n_blocks = inter // 128
    total_blocks = tiles_n * n_blocks
    swz = _swizzle_n16_params(tiles_n, n_blocks)
    w_policy = _swapab_weight_cache_policy(bn)

    if _use_swapab_split(P_max, inter, bn, ctx.sm_count):
        num_clusters = max(1, min(ctx.sm_count // 2, total_blocks))
        grid_x = 2 * num_clusters
        kname = _SWAPAB_SPLIT_KERNELS[bn]
    else:
        forced_ctas = _env_swapab_ctas()
        ctas = 2 if (forced_ctas == 2 and (bn, 2) in _SWAPAB_SWIGLU_KERNELS) else 1
        kname = _SWAPAB_SWIGLU_KERNELS[(bn, ctas)]
        grid_x = max(1, min(ctx.sm_count * ctas, total_blocks))

    with device_guard(a_fp8.device):
        _cached_kernel(kname)(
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
        )
    return dq, sd
