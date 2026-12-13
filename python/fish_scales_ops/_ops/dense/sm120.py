"""SM120/SM121 (RTX 5090 / RTX PRO 6000) CuTe-DSL AOT Dense MXFP8, BSFP8, Small-M & BF16 launchers."""
from __future__ import annotations

import contextlib
import functools
import math
from typing import Optional

import torch

from ..._core.buffers import dummy_f32, dummy_i32, dummy_u16, streamk_flags_i32
from ..._core.config import get_config, log_stderr
from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.loader import get_kernel, get_tuning_table
from ..._core.plan import (
    ZERO_WORKSPACE,
    LaunchPlan,
    WorkspaceSpec,
    cached_planner,
    epilogue_label,
)
from ..._core.routing import resolve_force_and_bi, select_dense_family
from ..._core.workspace import alloc_workspace
from .._align import require_bf16_vector_aligned, require_tma_aligned
from ..quant import (
    quantize_1x32_packed,
    quantize_1x128_packed,
    repack_fp8_act_scales,
    repack_fp8_wgt_scales,
)
from .base import (
    DenseBase,
    _plan_smallm_launch,
    _sm120_smallm_rules_cached,
    _validate_dense_epilogue,
    compute_split_k,
    dense_pdl_flag,
    parse_force_ksplit,
    raw_flat_i32,
)

_SMALLM_PREQUANT_KERNELS: dict[str, str] = {
    "m8_rt2": "dense_smallm_prequant_m8_sm120",
    "m8_rt1": "dense_smallm_prequant_m8_rt1_sm120",
    "m16_rt2": "dense_smallm_prequant_m16_rt2_sm120",
    "m16_rt1": "dense_smallm_prequant_m16_rt1_sm120",
    "m64": "dense_smallm_prequant_sm120",
}

_SMALLM_BF16X_KERNELS: dict[str, str] = {
    "m8_rt2": "dense_smallm_bf16x_m8_sm120",
    "m8_rt1": "dense_smallm_bf16x_m8_rt1_sm120",
    "m16_rt2": "dense_smallm_bf16x_m16_rt2_sm120",
    "m16_rt1": "dense_smallm_bf16x_m16_rt1_sm120",
    "m64": "dense_smallm_bf16x_sm120",
}

_SMALLM_BF16X_FP4_KERNELS: dict[str, str] = {
    "m8_rt2": "dense_smallm_bf16x_m8_sm120_fp4",
    "m8_rt1": "dense_smallm_bf16x_m8_rt1_sm120_fp4",
    "m16_rt1": "dense_smallm_bf16x_m16_rt1_sm120_fp4",
    "m64": "dense_smallm_bf16x_sm120_fp4",
}

_SMALLM_PREQUANT_FP4_KERNELS: dict[str, str] = {
    "m8_rt2": "dense_smallm_prequant_m8_sm120_fp4",
    "m8_rt1": "dense_smallm_prequant_m8_rt1_sm120_fp4",
    "m16_rt1": "dense_smallm_prequant_m16_rt1_sm120_fp4",
    "m64": "dense_smallm_prequant_sm120_fp4",
}

_MXFP4_BF16_KERNELS: dict[tuple[int, int], str] = {
    (256, 128): "dense_mxfp8_bf16_256x128_sm120_fp4",
    (128, 128): "dense_mxfp8_bf16_sm120_fp4",
    (128, 64): "dense_mxfp8_bf16_128x64_sm120_fp4",
    (64, 64): "dense_mxfp8_bf16_64x64_sm120_fp4",
    (32, 64): "dense_mxfp8_bf16_32x64_sm120_fp4",
}

_MXFP8_DP_BF16_KERNELS: dict[tuple[int, int], str] = {
    (160, 128): "dense_mxfp8_bf16_160x128_sm120",
    (96, 128): "dense_mxfp8_bf16_96x128_sm120",
    (64, 128): "dense_mxfp8_bf16_64x128_sm120",
    (32, 128): "dense_mxfp8_bf16_32x128_sm120",
    (16, 128): "dense_mxfp8_bf16_16x128_sm120",
    (128, 64): "dense_mxfp8_bf16_128x64_sm120",
    (64, 64): "dense_mxfp8_bf16_64x64_sm120",
    (32, 64): "dense_mxfp8_bf16_32x64_sm120",
    (16, 64): "dense_mxfp8_bf16_16x64_sm120",
}

_MXFP8_DP_QUANT_KERNELS: dict[tuple[int, int], str] = {
    (160, 128): "dense_mxfp8_quant_160x128_sm120",
    (96, 128): "dense_mxfp8_quant_96x128_sm120",
    (64, 128): "dense_mxfp8_quant_64x128_sm120",
    (32, 128): "dense_mxfp8_quant_32x128_sm120",
    (16, 128): "dense_mxfp8_quant_16x128_sm120",
    (128, 64): "dense_mxfp8_quant_128x64_sm120",
    (64, 64): "dense_mxfp8_quant_64x64_sm120",
    (32, 64): "dense_mxfp8_quant_32x64_sm120",
    (16, 64): "dense_mxfp8_quant_16x64_sm120",
}

_MXFP8_SPLITK_KERNELS: dict[tuple[int, int], str] = {
    (32, 64): "dense_mxfp8_splitk_32x64_sm120",
    (64, 64): "dense_mxfp8_splitk_sm120",
    (128, 64): "dense_mxfp8_splitk_128x64_sm120",
    (96, 128): "dense_mxfp8_splitk_96x128_sm120",
    (128, 128): "dense_mxfp8_splitk_128x128_sm120",
}

_BSFP8_DP_KERNELS: dict[tuple[int, int], str] = {
    (160, 128): "dense_bsfp8_160x128_sm120",
    (96, 128): "dense_bsfp8_96x128_sm120",
    (64, 128): "dense_bsfp8_64x128_sm120",
    (32, 128): "dense_bsfp8_32x128_sm120",
    (16, 128): "dense_bsfp8_16x128_sm120",
    (128, 64): "dense_bsfp8_128x64_sm120",
    (64, 64): "dense_bsfp8_64x64_sm120",
    (32, 64): "dense_bsfp8_32x64_sm120",
    (16, 64): "dense_bsfp8_16x64_sm120",
}

_BSFP8_SPLITK_KERNELS: dict[tuple[int, int], str] = {
    (32, 64): "dense_bsfp8_splitk_32x64_sm120",
    (64, 64): "dense_bsfp8_splitk_64x64_sm120",
    (128, 64): "dense_bsfp8_splitk_128x64_sm120",
    (96, 128): "dense_bsfp8_splitk_96x128_sm120",
    (128, 128): "dense_bsfp8_splitk_128x128_sm120",
}


def _packed_scale_matrix(
    t: torch.Tensor, rows: int, kb: int, name: str, *, allow_copy: bool,
) -> torch.Tensor:
    """Accept exactly raw_flat_i32 storage order, exposing two axes to the host wrapper.

    Singleton axes of a contiguous tensor may have arbitrary strides. For a
    non-contiguous matrix, a compact transpose must have strides (1, rows).
    Only direct backend callers may request a non-canonical matrix copy.
    """
    if t.dtype != torch.int32 or t.layout != torch.strided:
        raise ValueError(f"{name} must be a strided int32 tensor")
    compact = t.is_contiguous() or (t.ndim == 2 and t.stride() == (1, t.size(0)))
    if not compact and not (allow_copy and t.ndim == 2 and t.size(1) == kb and t.size(0) >= rows):
        raw_flat_i32(t)  # preserve the public layout diagnostic
    words = t.numel()
    if words < rows * kb:
        raise ValueError(
            f"fish_scales_ops::linear_mxfp8_raw: {name} has {words} int32 words, "
            f"below required minimum {rows * kb}"
        )

    # Shape and pitch alone cannot prove the backing storage still spans the
    # entire view. Check both packed operands before handing them to the host
    # wrapper. For a private strided copy include the gaps before reading it.
    span = words if compact else 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
    offset = t.storage_offset()
    if offset < 0 or (offset + span) * t.element_size() > t.untyped_storage().nbytes():
        raise ValueError(f"{name} view exceeds its backing storage")
    if not compact:
        return t.t().contiguous().t()
    return t if t.ndim == 2 else t.view(-1, 1)


def _validate_mxfp8_scales(
    op: str,
    sx_int32: Optional[torch.Tensor],
    sw_int32: torch.Tensor,
    M: int,
    N: int,
    K: int,
) -> tuple[Optional[torch.Tensor], torch.Tensor]:
    """Validate packed UE8M0 scale capacities and column-major [K//128, M_pad] / [K//128, N] order."""
    m_pad = (M + 3) & ~3
    kb = K >> 7
    if sx_int32 is not None:
        need_sx = m_pad * kb
        if sx_int32.numel() < need_sx:
            raise ValueError(
                f"{op}: sx_int32 has {sx_int32.numel()} elements, need >= {need_sx} (m_pad={m_pad}, K/128={kb})"
            )
        if sx_int32.dim() == 2 and not sx_int32.is_contiguous() and not sx_int32.t().is_contiguous():
            if int(sx_int32.shape[1]) == kb and int(sx_int32.shape[0]) >= m_pad:
                sx_int32 = sx_int32.t().contiguous().t()
    need_sw = N * kb
    if sw_int32.numel() < need_sw:
        raise ValueError(
            f"{op}: sw_int32 has {sw_int32.numel()} elements, need >= {need_sw} (N={N}, K/128={kb})"
        )
    if sw_int32.dim() == 2 and not sw_int32.is_contiguous() and not sw_int32.t().is_contiguous():
        if int(sw_int32.shape[1]) == kb and int(sw_int32.shape[0]) >= N:
            sw_int32 = sw_int32.t().contiguous().t()
    return sx_int32, sw_int32


def _even_split_k(target_s: int, max_s: int, k_blocks: int, tiles: int, sm_count: int) -> int:
    split_k = max(1, min(max_s, target_s, max(1, k_blocks // 4)))
    if split_k == 5 and (k_blocks & 3) == 0 and (k_blocks % 5) != 0 and 4 * tiles >= (sm_count * 3) // 4:
        return 4
    return split_k


def _zero_k_dense_bf16(
    M: int,
    N: int,
    dev: torch.device,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    act_code: int,
) -> torch.Tensor:
    """Exact zero-GEMM result for K == 0 with optional bias / erf-GELU / residual."""
    if bias is None and residual is None:
        return torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
    with device_guard(dev):
        acc = torch.zeros((M, N), dtype=torch.float32, device=dev)
        if bias is not None:
            acc = acc + bias.to(torch.float32)
        if act_code == 1:
            acc = torch.nn.functional.gelu(acc, approximate="none")
        if residual is not None:
            acc = acc + residual.to(torch.float32)
        return acc.to(torch.bfloat16)


def plan_hybrid_sk(
    tiles: int,
    total_kp: int,
    sm_count: int,
    bi: int,
    disable_sk: bool,
) -> tuple[int, int, int]:
    """Return (dp_tiles, sk_tiles, grid_x) for persistent Hybrid Stream-K."""
    if bi != 0 or disable_sk or tiles <= 0 or total_kp < 8:
        return tiles, 0, min(max(1, tiles), sm_count)
    if tiles < sm_count:
        if total_kp < 32:
            return tiles, 0, tiles
        max_k = min(4, sm_count // tiles, total_kp // 8)
        if max_k >= 2:
            return 0, tiles, tiles * max_k
        return tiles, 0, tiles
    full_waves = tiles // sm_count
    rem = tiles - full_waves * sm_count
    if rem == 0:
        return tiles, 0, sm_count
    dp_eff = float(tiles) / float((full_waves + 1) * sm_count)
    # 2-wave Stream-K (sk = sm + rem -> at most 2 CTAs/tile, zero multi-peer serial wait):
    # - full_waves >= 2: partials are amortized across >= 2 full waves (e.g. q2b_fc1 M=1079).
    # - full_waves == 1: require long K (total_kp >= 32) and heavy tail imbalance (dp_eff < 0.82)
    #   so short-K multi-wave GEMMs (gate_up K=2560, q2b_fc1 M=533 K=1280) stay pure DP.
    if (full_waves >= 2 and dp_eff < 0.94) or (
        full_waves == 1 and ((total_kp >= 32 and dp_eff < 0.82) or (total_kp >= 16 and dp_eff < 0.62))
    ):
        return (full_waves - 1) * sm_count, sm_count + rem, sm_count
    return tiles, 0, sm_count


def _sk_uniform_merges(sk_tiles: int, total_kp: int, grid_x: int) -> int:
    """Count cross-CTA partial merges under uniform Stream-K over [0, sk_tiles * total_kp)."""
    if sk_tiles <= 0 or grid_x <= 1:
        return 0
    total_iters = sk_tiles * total_kp
    base = total_iters // grid_x
    extra = total_iters - base * grid_x
    merges = 0
    pos = 0
    for r in range(grid_x):
        length = base + (1 if r < extra else 0)
        end = pos + length
        if r < grid_x - 1 and length > 0 and end < total_iters and (end % total_kp) != 0:
            merges += 1
        pos = end
    return merges


def _sk_lower_hull_atoms(max_iters: int, total_kp: int) -> list[tuple[int, int]]:
    """Vertices of the Klein sail (lower continued-fraction hull) of t / c <= max_iters / total_kp."""
    g = math.gcd(max_iters, total_kp)
    p, q = max_iters // g, total_kp // g
    lo_t, lo_c = 0, 1
    hi_t, hi_c = 1, 0
    atoms: list[tuple[int, int]] = []
    while True:
        num_lo = lo_c * p - lo_t * q
        den_hi = hi_t * q - hi_c * p
        if den_hi == 0:
            break
        k_right = num_lo // den_hi
        if k_right > 0:
            if lo_t > 0:
                atoms.append((lo_t, lo_c))
            atoms.append((lo_t + hi_t, lo_c + hi_c))
            if k_right > 1:
                atoms.append((lo_t + k_right * hi_t, lo_c + k_right * hi_c))
            lo_t += k_right * hi_t
            lo_c += k_right * hi_c
            if lo_t * q == lo_c * p:
                break
        num_hi = hi_t * q - hi_c * p
        den_lo = lo_c * p - lo_t * q
        if den_lo == 0:
            break
        k_left = (num_hi - 1) // den_lo
        if k_left > 0:
            hi_t += k_left * lo_t
            hi_c += k_left * lo_c
        else:
            lo_t += hi_t
            lo_c += hi_c
            atoms.append((lo_t, lo_c))
            break
    c1 = (total_kp + max_iters - 1) // max_iters
    atoms.append((1, c1))
    atoms.append((p, q))
    return sorted({(t, c) for t, c in atoms if t >= 1 and c >= 1}, key=lambda x: (x[0] / x[1], x[1]))


@functools.lru_cache(maxsize=1024)
def plan_sk_boundary_split(
    sk_tiles: int,
    total_kp: int,
    grid_x: int,
    min_saved_merges: int = 1,
) -> tuple[int, int, int, int]:
    """Compute packed 2-region + tail tile-boundary-aligned Stream-K schedule (sk_p0..sk_p3).

    Minimizes cross-CTA partial merges while strictly preserving max_k_iters <= ceil(sk_tiles * total_kp / grid_x)
    and exact contiguous non-overlapping coverage of [0, sk_tiles * total_kp). Returns (0, 0, 0, 0) when
    uniform Stream-K is already optimal (or saves fewer than `min_saved_merges` merges).
    """
    if (
        sk_tiles <= 0
        or total_kp <= 0
        or grid_x <= 1
        or sk_tiles > 0x7FFF
        or grid_x > 0x7FFF
    ):
        return (0, 0, 0, 0)

    total_iters = sk_tiles * total_kp
    max_iters = (total_iters + grid_x - 1) // grid_x
    u_merges = _sk_uniform_merges(sk_tiles, total_kp, grid_x)
    if u_merges < min_saved_merges:
        return (0, 0, 0, 0)

    atoms = [(t, c) for (t, c) in _sk_lower_hull_atoms(max_iters, total_kp) if t <= sk_tiles and c <= grid_x]
    atom_merges = {(t, c): _sk_uniform_merges(t, total_kp, c) for (t, c) in atoms}

    best_key = (u_merges, 0, 0)
    best_pack = (0, 0, 0, 0)

    def _try(nA: int, tA: int, cA: int, nB: int, tB: int, cB: int) -> None:
        nonlocal best_key, best_pack
        if nA < 0 or nB < 0:
            return
        if nA == 0 and nB > 0:
            nA, tA, cA, nB, tB, cB = nB, tB, cB, 0, 0, 0
        if nA == 0:
            return
        if nB == 0:
            tB, cB = 0, 0
        tR = sk_tiles - nA * tA - nB * tB
        c_used = nA * cA + nB * cB
        if tR < 0 or c_used > grid_x:
            return
        if tR == 0:
            cR = 0
            tail_m = 0
        else:
            cR = (tR * total_kp + max_iters - 1) // max_iters
            if c_used + cR > grid_x:
                return
            tail_m = _sk_uniform_merges(tR, total_kp, cR)
        merges = nA * atom_merges[(tA, cA)] + (nB * atom_merges[(tB, cB)] if nB > 0 else 0) + tail_m
        if merges > u_merges - min_saved_merges:
            return
        n_reg = 1 + (1 if nB > 0 else 0) + (1 if tR > 0 else 0)
        idle = grid_x - (c_used + cR)
        key = (merges, n_reg, idle)
        if key < best_key:
            best_key = key
            best_pack = (
                nA | (cA << 15),
                tA | (nB << 15),
                cB | (tB << 15),
                cR,
            )

    for tA, cA in atoms:
        nmax = min(sk_tiles // tA, grid_x // cA)
        _try(nmax, tA, cA, 0, 0, 0)
        if nmax > 0:
            _try(nmax - 1, tA, cA, 0, 0, 0)

    m_len = len(atoms)
    for i in range(m_len):
        tA, cA = atoms[i]
        for j in range(i + 1, m_len):
            tB, cB = atoms[j]
            det = tA * cB - tB * cA
            if det == 0:
                continue
            numA = sk_tiles * cB - grid_x * tB
            numB = tA * grid_x - cA * sk_tiles
            if det < 0:
                det, numA, numB = -det, -numA, -numB
            if numA < -det or numB < -det:
                continue
            nA0 = numA // det
            nB0 = numB // det
            for dA in (-1, 0, 1):
                nA = nA0 + dA
                if nA < 0 or nA * tA > sk_tiles or nA * cA > grid_x:
                    continue
                nB_max = min((sk_tiles - nA * tA) // tB, (grid_x - nA * cA) // cB)
                for nB in {nB0 - 1, nB0, nB0 + 1, nB_max, max(0, nB_max - 1)}:
                    _try(nA, tA, cA, nB, tB, cB)
            for dB in (-1, 0, 1):
                nB = nB0 + dB
                if nB < 0 or nB * tB > sk_tiles or nB * cB > grid_x:
                    continue
                nA_max = min((sk_tiles - nB * tB) // tA, (grid_x - nB * cB) // cA)
                _try(nA_max, tA, cA, nB, tB, cB)
                if nA_max > 0:
                    _try(nA_max - 1, tA, cA, nB, tB, cB)

    return best_pack


def decode_sk_cta_range(
    sk_tiles: int,
    total_kp: int,
    grid_x: int,
    rank: int,
    sk_p0: int,
    sk_p1: int,
    sk_p2: int,
    sk_p3: int,
) -> tuple[int, int, int, int]:
    """Exact Python mirror of GPU `_sk_decode_cta_range` for CPU verification."""
    if sk_tiles <= 0:
        return 0, 0, 0, 0
    sk_iters = sk_tiles * total_kp
    if sk_p0 == 0:
        base_eff = sk_iters // grid_x
        extra_eff = sk_iters - base_eff * grid_x
        if rank < extra_eff:
            iter_start = rank * (base_eff + 1)
            iter_end = iter_start + base_eff + 1
        else:
            iter_start = extra_eff * (base_eff + 1) + (rank - extra_eff) * base_eff
            iter_end = iter_start + base_eff
        return iter_start, iter_end, base_eff, extra_eff
    nA = sk_p0 & 0x7FFF
    cA = sk_p0 >> 15
    tA = sk_p1 & 0x7FFF
    nB = sk_p1 >> 15
    cB = sk_p2 & 0x7FFF
    tB = sk_p2 >> 15
    cR = sk_p3
    c_a_tot = nA * cA
    c_ab_tot = c_a_tot + nB * cB
    c_act = c_ab_tot + cR
    if rank >= c_act:
        return sk_iters, sk_iters, 0, 0
    if rank < c_a_tot:
        gid = rank // cA
        pos = rank - gid * cA
        grp_rank_start = gid * cA
        grp_iter_start = gid * tA * total_kp
        grp_w = tA * total_kp
        grp_c = cA
    elif rank < c_ab_tot:
        rB = rank - c_a_tot
        gid = rB // cB
        pos = rB - gid * cB
        grp_rank_start = c_a_tot + gid * cB
        grp_iter_start = (nA * tA + gid * tB) * total_kp
        grp_w = tB * total_kp
        grp_c = cB
    else:
        pos = rank - c_ab_tot
        grp_rank_start = c_ab_tot
        tR = sk_tiles - nA * tA - nB * tB
        grp_iter_start = (nA * tA + nB * tB) * total_kp
        grp_w = tR * total_kp
        grp_c = cR
    grp_base = grp_w // grp_c
    grp_extra = grp_w - grp_base * grp_c
    base_eff = grp_base
    extra_eff = grp_rank_start + grp_extra
    if pos < grp_extra:
        iter_start = grp_iter_start + pos * (grp_base + 1)
        iter_end = iter_start + grp_base + 1
    else:
        iter_start = grp_iter_start + grp_extra * (grp_base + 1) + (pos - grp_extra) * grp_base
        iter_end = iter_start + grp_base
    return iter_start, iter_end, base_eff, extra_eff


def _mxfp4_tiles(
    M: int, N: int, K: int, sm: int, bi: int, force: int, disable_sk: bool, fam: dict,
) -> tuple[int, int, int]:
    """Choose a packed-weight CTA tile and split count using the tuned wave thresholds."""
    kb = K // 128
    max_s = int(fam["splitk_max_s"])
    num = int(fam["splitk_tile_ratio_num"])
    den = max(1, int(fam["splitk_tile_ratio_den"]))
    split_ok = not bi and not disable_sk and kb > 1 and force != 1
    if split_ok and force > 1:
        return 64, 64, min(force, kb)
    tiles_256 = ((M + 255) // 256) * ((N + 127) // 128)
    tiles_128 = ((M + 127) // 128) * ((N + 127) // 128)
    tiles_128x64 = ((M + 127) // 128) * ((N + 63) // 64)
    tiles_64 = ((M + 63) // 64) * ((N + 63) // 64)
    tiles_32 = ((M + 31) // 32) * ((N + 63) // 64)
    if M >= 2048 and tiles_256 >= 6 * sm:
        return 256, 128, 1
    if (M >= 256 and tiles_128 * den >= sm * num) or (M >= 128 and tiles_128 >= sm):
        return 128, 128, 1
    if (M >= 256 and tiles_128x64 * den >= sm * num) or (M >= 128 and tiles_64 > sm):
        return 128, 64, 1
    if (M >= 128 and tiles_64 * den >= sm * num) or (M >= 64 and tiles_32 > sm):
        return 64, 64, 1

    # A 64-row split-K tile saves a second read of the same weights on narrow projections.
    target = (sm + tiles_64 - 1) // max(1, tiles_64)
    if split_ok and 33 <= M <= 64 and tiles_64 <= 48 and kb >= 16:
        split = min(4, max_s, target, kb // 4)
        if split > 1:
            return 64, 64, split
    if split_ok and kb >= int(fam["splitk_min_k_blocks"]) and tiles_32 * den < sm * num and (M < 16 or tiles_32 < 32):
        split = min(max_s, target, kb // 2)
        if split > 1:
            return 64, 64, split
    return (32, 64, 1) if M <= 128 or tiles_64 * den < sm * num else (64, 64, 1)


def _plan_mxfp4(
    M: int, N: int, K: int, sm: int, arch: str, epi: str, quantized: bool, bi: int,
    force: int, disable_sk: bool, pdl: int, weights_ready: bool,
) -> LaunchPlan:
    fam = get_tuning_table(12)["families"]["dense_mxfp8"]
    tm, tn, split = _mxfp4_tiles(M, N, K, sm, bi, force, disable_sk, fam)
    if quantized and split == 1:
        tm = tn = 128
    swizzle = max(0, int(fam.get("raster_swizzle_log2", 0)))
    grid = max(1, ((M + tm - 1) // tm) * ((N + tn - 1) // tn))
    ws = ZERO_WORKSPACE
    extra = (("swizzle_log2", swizzle), ("pdl_flag", pdl), ("stages", 4 if tm == 32 else 3),
             ("min_blocks", 2 if tm <= 64 else 1))
    if split > 1:
        kernel = "dense_mxfp8_splitk_sm120_fp4"
        reduce = "dense_splitk_reduce_quant_sm120" if quantized else "dense_splitk_reduce_bf16_sm120"
        ws = WorkspaceSpec(split * M * N * 4, 256, False, True, True)
        extra += (("reduce_kernel", reduce),)
    elif quantized:
        kernel = "dense_mxfp8_quant_sm120_fp4"
    else:
        kernel = _MXFP4_BF16_KERNELS[(tm, tn)]
        if tn == 128:
            dp, sk, grid = plan_hybrid_sk(grid, K // 128, sm, bi, disable_sk or force == 1)
            extra += (("dp_tiles", dp), ("sk_tiles", sk))
            if sk:
                ws = WorkspaceSpec(grid * tm * tn * 4, 256, False, True, False)
    return LaunchPlan(
        arch=arch, op_family="sm120.mxfp4", kernel_id=kernel, grid=(grid, 1, 1),
        cluster=(1, 1, 1), tile=(tm, tn, 64 if tm == 256 else 128), split_k=split,
        input_layout="mxfp8_1x32_ue8m0_colmajor",
        output_layout="mxfp8_1x32_ue8m0_colmajor" if quantized else "bf16_row_major",
        workspace=ws, pdl=bool(pdl), weights_ready=weights_ready, epilogue=epi, extra=extra,
    )


def plan_mxfp8_dense(
    M: int, N: int, K: int, ctx: DeviceContext, *, plain_prequant: bool = False,
) -> tuple[int, int, int, int, int, int, int]:
    """Parameterized SM120 MXFP8 dense tile & split-K planner reading tuned/sm120a.json.

    Returns (tile_m, tile_n, stages, min_blocks, split_k, swizzle_log2, pdl).
    Every DP tile accumulates along k=0,32,64,... identically.
    """
    cfg = get_config()
    fam_cfg = get_tuning_table(ctx.sm_major)["families"]["dense_mxfp8"]
    swizzle_log2 = max(0, int(fam_cfg.get("raster_swizzle_log2", 0)))
    pdl = dense_pdl_flag(fam_cfg)

    force_override = parse_force_ksplit()
    bi, force = resolve_force_and_bi(fam_cfg, force_override=force_override, arch_major=ctx.sm_major)

    sm_count = max(1, ctx.sm_count)
    k_blocks = K // 128
    min_kb = int(fam_cfg["splitk_min_k_blocks"])
    max_s = int(fam_cfg["splitk_max_s"])
    ratio_num = int(fam_cfg["splitk_tile_ratio_num"])
    ratio_den = max(1, int(fam_cfg["splitk_tile_ratio_den"]))

    tiles_n128 = max(1, N // 128)
    tiles_n64 = max(1, N // 64)
    tiles_256 = ((M + 255) // 256) * tiles_n128
    tiles_160 = ((M + 159) // 160) * tiles_n128
    tiles_128 = ((M + 127) // 128) * tiles_n128
    tiles_96 = ((M + 95) // 96) * tiles_n128
    tiles_64x128 = ((M + 63) // 64) * tiles_n128
    tiles_32x128 = ((M + 31) // 32) * tiles_n128
    tiles_128x64 = ((M + 127) // 128) * tiles_n64
    tiles_64 = ((M + 63) // 64) * tiles_n64
    tiles_32 = ((M + 31) // 32) * tiles_n64

    if bi == 0 and not cfg.disable_streamk and k_blocks > 1 and force >= 1:
        split_k = min(force, k_blocks)
        if split_k > 1:
            if M > 192:
                return 128, 128, 2, 1, split_k, swizzle_log2, pdl
            if M > 128:
                return 96, 128, 2, 1, split_k, swizzle_log2, pdl
            if M > 64:
                return 128, 64, 2, 1, split_k, swizzle_log2, pdl
            if M > 32:
                return 64, 64, 4, 2, split_k, swizzle_log2, pdl
            return 32, 64, 3, 2, split_k, swizzle_log2, pdl

    # Extreme small-M wide-N (M <= 16, K <= 4096, N >= 6144): 6-stage 16x128 (1 CTA/SM, zero m=16..31 warp waste)
    if M <= 16 and k_blocks <= 32 and tiles_n128 >= 48:
        return 16, 128, 6, 1, 1, swizzle_log2, pdl

    # Narrow-N small-M single-launch (M <= 16, N < 4096): 8-stage 16x64x128 (1 CTA/SM, zero Split-K/reduce overhead)
    if M <= 16 and tiles_n128 < 32 and tiles_n64 >= 6:
        return 16, 64, 8, 1, 1, swizzle_log2, pdl

    sk_ok = (bi == 0) and (not cfg.disable_streamk) and (force != 1)

    # Narrow-N K=4096 (16 < M <= 64): single-launch 6-stage 32x64x128 (1 CTA/SM, full 128B TMA)
    # beats 2-launch FP32 split-K once the grid has >= 32 CTAs (avoids 4*M*N*4 partial R/W + reduce launch).
    if M <= 64 and tiles_n128 < 32 and k_blocks == 32 and tiles_32 >= 32 and tiles_32 <= sm_count:
        return 32, 64, 6, 1, 1, swizzle_log2, pdl

    # Narrow-N long-K (N < 4096, K >= 4096, 16 < M <= 256): dedicated 1-wave WS-TMA split-K + 170-SM reduce
    if sk_ok and M <= 256 and tiles_n128 < 32 and k_blocks >= 32:
        if M <= 32:
            target_s = (sm_count // tiles_32) if tiles_32 >= 20 else ((sm_count + tiles_32 - 1) // max(1, tiles_32))
            split_k = _even_split_k(target_s, max_s, k_blocks, tiles_32, sm_count)
            if split_k > 1:
                return 32, 64, 3, 2, split_k, swizzle_log2, pdl
        elif M <= 64:
            target_s = (sm_count // tiles_64) if tiles_64 >= 20 else ((sm_count + tiles_64 - 1) // max(1, tiles_64))
            split_k = _even_split_k(target_s, max_s, k_blocks, tiles_64, sm_count)
            if split_k > 1:
                return 64, 64, 4, 2, split_k, swizzle_log2, pdl
        elif M <= 128:
            target_s = (
                (sm_count // tiles_128x64)
                if tiles_128x64 >= 20
                else ((sm_count + tiles_128x64 - 1) // max(1, tiles_128x64))
            )
            split_k = _even_split_k(target_s, max_s, k_blocks, tiles_128x64, sm_count)
            if split_k > 1:
                return 128, 64, 2, 1, split_k, swizzle_log2, pdl
        elif M <= 192:
            target_s = (
                (sm_count // tiles_96)
                if tiles_96 >= 20
                else ((sm_count + tiles_96 - 1) // max(1, tiles_96))
            )
            split_k = _even_split_k(target_s, max_s, k_blocks, tiles_96, sm_count)
            if split_k > 1:
                return 96, 128, 2, 1, split_k, swizzle_log2, pdl
        else:
            target_s = (
                (sm_count // tiles_128)
                if tiles_128 >= 20
                else ((sm_count + tiles_128 - 1) // max(1, tiles_128))
            )
            split_k = _even_split_k(target_s, max_s, k_blocks, tiles_128, sm_count)
            if split_k > 1:
                return 128, 128, 2, 1, split_k, swizzle_log2, pdl

    if M >= 2048 and tiles_256 * 2 >= 3 * sm_count:
        return 256, 128, 3, 1, 1, swizzle_log2, pdl

    # Large-M clean 2-wave 160x128 (zero M-waste, >= 90% 2-wave fill, e.g. cubic 2560: 320/340 CTAs)
    if M >= 2048 and (M % 160 == 0) and tiles_160 <= 2 * sm_count and tiles_160 * 10 >= 18 * sm_count:
        return 160, 128, 2, 1, 1, swizzle_log2, pdl

    # 2-wave -> 1-wave collapse via 160x128 (e.g. gate_up M=160: 152 CTAs; q2b_fc1 M=533: 160 CTAs)
    if M > 128 and tiles_128 > sm_count and tiles_160 <= sm_count and tiles_160 * 4 >= sm_count * 3:
        return 160, 128, 2, 1, 1, swizzle_log2, pdl

    # 1-wave M-waste collapse via 96x128 (e.g. 35a3 wqkv_gated N=9216 & 4b gate N=9728 at M=160,192: 144/152 CTAs, -25% work)
    if 128 < M <= 192 and tiles_128 <= sm_count and tiles_96 <= sm_count and tiles_96 * 4 >= sm_count * 3:
        return 96, 128, 2, 1, 1, swizzle_log2, pdl

    # Wide-N (N >= 12288) off-grid M in (128, 2048): pick TileM minimizing wave*(TM+TN) & M-padding waste.
    # When 96/128 spill into a thin 2nd wave (> sm_count) while 64x128 fits cleanly in <= 2 waves with 0 M-waste
    # (e.g. gdn_in_proj M=192 N=12288: 288 CTAs, 2*(64+128)=384 < 2*(96+128)=448), 3-stage 64x128 wins cleanly.
    if 128 < M < 2048 and tiles_n128 >= 96:
        w64 = ((M + 63) // 64) * 64 - M
        w96 = ((M + 95) // 96) * 96 - M
        w128 = ((M + 127) // 128) * 128 - M
        w160 = ((M + 159) // 160) * 160 - M
        if w64 == 0 and tiles_96 > sm_count and tiles_128 > sm_count and tiles_64x128 <= 2 * sm_count:
            return 64, 128, 3, 1, 1, swizzle_log2, pdl
        sk_rescue_128 = (
            sk_ok
            and k_blocks >= 16
            and sm_count < tiles_128
            and tiles_128 * 100 < sm_count * 124
        )
        if w160 <= w128 and w160 <= w96 and not (sk_rescue_128 and tiles_160 > sm_count):
            return 160, 128, 2, 1, 1, swizzle_log2, pdl
        if w128 <= w96 or (sk_rescue_128 and tiles_96 > sm_count):
            return 128, 128, 2, 1, 1, swizzle_log2, pdl
        return 96, 128, 2, 1, 1, swizzle_log2, pdl

    # Mid-M (64 < M <= 96) 1-wave 32x128 6-stage (e.g. q2b_fc1 M=78: 3 * 40 = 120 CTAs, -25% M-padding)
    if 64 < M <= 96 and tiles_32x128 * ratio_den >= sm_count * ratio_num and tiles_32x128 <= sm_count:
        return 32, 128, 6, 1, 1, swizzle_log2, pdl

    under_sk_k = (
        min(4, sm_count // max(1, tiles_128), k_blocks // 8)
        if (sk_ok and k_blocks >= 32)
        else 1
    )
    eff_tiles_128 = tiles_128 * max(1, under_sk_k)

    # Under-filled 1-wave rescue: 3-stage 64x128 fills 1 wave (e.g. 30a3 wqkv M=160,192,256; 4b wqkv M=128; 35a3 wqkv_gated M=96)
    if (
        (M > 128 or (M >= 96 and tiles_64 > sm_count))
        and under_sk_k <= 1
        and tiles_128 < sm_count
        and tiles_64x128 * ratio_den >= sm_count * ratio_num
        and tiles_64x128 <= sm_count
    ):
        return 64, 128, 3, 1, 1, swizzle_log2, pdl

    # Wide-N M in (64, 96] where 64x128 would spill > 1 wave: 96x128 keeps exact same 1-wave grid as 128x128 with -25% work
    if 64 < M <= 96 and under_sk_k <= 1 and tiles_96 * ratio_den >= sm_count * ratio_num and tiles_96 <= sm_count:
        return 96, 128, 2, 1, 1, swizzle_log2, pdl

    # Single-launch tile selection (using tuned ratio_num / ratio_den and sm_count wave-fill):
    if (M >= 128 or (M >= 96 and tiles_64 > sm_count)) and eff_tiles_128 * ratio_den >= sm_count * ratio_num:
        return 128, 128, 2, 1, 1, swizzle_log2, pdl
    if (M >= 256 and tiles_128x64 * ratio_den >= sm_count * ratio_num) or (M >= 128 and tiles_64 > sm_count):
        return 128, 64, 2, 1, 1, swizzle_log2, pdl
    if (M >= 128 and tiles_64 * ratio_den >= sm_count * ratio_num) or (M >= 64 and tiles_32 > sm_count):
        return 64, 64, 4, 2, 1, swizzle_log2, pdl

    # Both SM120 BF16-output DP kernels (32x64 BK64 and 64x64) fit two CTAs
    # per SM. With exactly two row tiles, merging them adds no M padding.
    # Only merge if it eliminates the second wave.
    if (
        plain_prequant and ctx.sm_minor == 0 and 32 < M < 64
        and tiles_64 <= 2 * sm_count < tiles_32
        and bi == 0 and force < 0 and not cfg.has_cascade_force
    ):
        return 64, 64, 4, 2, 1, swizzle_log2, pdl

    # Under-filled mid/small M: single-launch 32x64 (6-stage K=128 1-CTA/SM when tiles_32 <= sm_count,
    # 6-stage K=64 2-CTA/SM when tiles_32 > sm_count so 171..340 CTAs fit in 1 wave).
    if (
        bi != 0
        or cfg.disable_streamk
        or force == 1
        or k_blocks < min_kb
        or tiles_32 * ratio_den >= sm_count * ratio_num
        or (M >= 16 and tiles_32 >= 32)
    ):
        if M <= 128 or tiles_64 * ratio_den < sm_count * ratio_num:
            return 32, 64, 6, (1 if tiles_32 <= sm_count else 2), 1, swizzle_log2, pdl
        return 64, 64, 4, 2, 1, swizzle_log2, pdl

    # Tiny tile count with sufficient K: WS-TMA split-K + vectorized BF16p reduce
    use_32x64_sk = M <= 32
    sk_tiles = tiles_32 if use_32x64_sk else tiles_64
    if sk_tiles >= 20:
        target_s = sm_count // sk_tiles
    else:
        target_s = (sm_count + sk_tiles - 1) // max(1, sk_tiles)
    split_k = max(1, min(max_s, target_s, max(1, k_blocks // 2)))
    if split_k > 1:
        log_stderr(
            f"dense_mxfp8 route=splitk s={split_k} M={M} N={N} K={K} tiles={sk_tiles} sm={sm_count}"
        )
        if use_32x64_sk:
            return 32, 64, 3, 2, split_k, swizzle_log2, pdl
        return 64, 64, 4, 2, split_k, swizzle_log2, pdl
    return 32, 64, 6, (1 if tiles_32 <= sm_count else 2), 1, swizzle_log2, pdl


# S1-D norm-epilogue route (spec ~/fso-work/opt/specs/S1-fused-norm-epilogue.md section 6.1): the projection Y = X W^T
# followed by [residual += Y ->] RMSNorm -> 1x32 MXFP8 (and optionally BF16) of the normalized row runs as the split-K
# GEMM plus dense_splitk_reduce_rmsnorm_sm120 (instead of split-K GEMM + reduce + a separate norm) exactly when:
# - a residual is given and the quantized output is requested (a BF16-only consumer keeps today's path);
# - N in {2048, 2560} (one CTA of N / 8 threads per row);
# - the prequant route is not the small-M family and plan_mxfp8_dense picks split-K (the band where today's path is
#   split-K GEMM + reduce kernel + norm). No new threshold: everything follows the existing plan.
# keel's C++ port (kernels/fso/v2/fso_v2_sm120.cc) mirrors this function line by line.
_NORM_ROUTE_N = (2048, 2560)


def select_dense_norm_route_sm120(M: int, N: int, K: int, has_residual: bool, want_quant: bool,
                                  ctx: DeviceContext) -> bool:
    if not has_residual or not want_quant:
        return False
    if N not in _NORM_ROUTE_N or M <= 0 or K <= 0 or K % 128 != 0:
        return False
    if select_dense_family(M, N, K, bf16x=False, quantized=False, ctx=ctx) == "sm120.smallm":
        return False
    return plan_mxfp8_dense(M, N, K, ctx)[4] > 1


def plan_bsfp8_tma_dense(M: int, N: int, K: int, ctx: DeviceContext) -> tuple[int, int, int, int]:
    """Parameterized SM120 WS-TMA Block-FP8 (1x128 x 128x128) tile & split-K planner reading tuned/sm120a.json.

    Returns (tile_m, tile_n, split_k, swizzle_log2) for N % 64 == 0 TMA-aligned inputs.
    """
    cfg = get_config()
    fam_cfg = get_tuning_table(ctx.sm_major)["families"]["dense_bsfp8"]
    swizzle_log2 = max(0, int(fam_cfg.get("raster_swizzle_log2", 0)))
    bi, force = resolve_force_and_bi(fam_cfg, force_override=parse_force_ksplit(), arch_major=ctx.sm_major)

    sm_count = max(1, ctx.sm_count)
    k_blocks = K // 128
    min_kb = int(fam_cfg["splitk_min_k_blocks"])
    max_s = int(fam_cfg["splitk_max_s"])
    ratio_num = int(fam_cfg["splitk_tile_ratio_num"])
    ratio_den = max(1, int(fam_cfg["splitk_tile_ratio_den"]))
    n128_ok = (N & 127) == 0

    tiles_n128 = max(1, N // 128)
    tiles_n64 = max(1, N // 64)
    tiles_256 = ((M + 255) // 256) * tiles_n128
    tiles_160 = ((M + 159) // 160) * tiles_n128
    tiles_128 = ((M + 127) // 128) * tiles_n128
    tiles_96 = ((M + 95) // 96) * tiles_n128
    tiles_64x128 = ((M + 63) // 64) * tiles_n128
    tiles_32x128 = ((M + 31) // 32) * tiles_n128
    tiles_128x64 = ((M + 127) // 128) * tiles_n64
    tiles_64 = ((M + 63) // 64) * tiles_n64
    tiles_32 = ((M + 31) // 32) * tiles_n64

    if bi == 0 and not cfg.disable_streamk and k_blocks > 1 and force >= 1:
        split_k = min(force, k_blocks)
        if split_k > 1:
            if n128_ok and M > 192:
                return 128, 128, split_k, swizzle_log2
            if n128_ok and M > 128:
                return 96, 128, split_k, swizzle_log2
            if M > 64:
                return 128, 64, split_k, swizzle_log2
            if M > 32:
                return 64, 64, split_k, swizzle_log2
            return 32, 64, split_k, swizzle_log2

    if n128_ok and M <= 16 and k_blocks <= 32 and tiles_n128 >= 48:
        return 16, 128, 1, swizzle_log2
    # Narrow-N single launch only up to K = 4096 (as the 16x128 rule above; 0.3.0's small_m_narrow_n has a K bound
    # too): at K = 9728 (down) 40 CTAs would scan 76 k-blocks each; the narrow-N long-K split-K rule below runs
    # 32x64 S=4 (160 CTAs) instead.
    if M <= 16 and tiles_n128 < 32 and tiles_n64 >= 6 and k_blocks <= 32:
        return 16, 64, 1, swizzle_log2

    sk_ok = (bi == 0) and (not cfg.disable_streamk) and (force != 1)

    if sk_ok and M <= 256 and tiles_n128 < 32 and k_blocks >= 32:
        if M <= 32:
            target_s = (sm_count // tiles_32) if tiles_32 >= 20 else ((sm_count + tiles_32 - 1) // max(1, tiles_32))
            split_k = _even_split_k(target_s, max_s, k_blocks, tiles_32, sm_count)
            if split_k > 1:
                return 32, 64, split_k, swizzle_log2
        elif M <= 64:
            target_s = (sm_count // tiles_64) if tiles_64 >= 20 else ((sm_count + tiles_64 - 1) // max(1, tiles_64))
            split_k = _even_split_k(target_s, max_s, k_blocks, tiles_64, sm_count)
            if split_k > 1:
                return 64, 64, split_k, swizzle_log2
        elif M <= 128 or not n128_ok:
            target_s = (
                (sm_count // tiles_128x64)
                if tiles_128x64 >= 20
                else ((sm_count + tiles_128x64 - 1) // max(1, tiles_128x64))
            )
            split_k = _even_split_k(target_s, max_s, k_blocks, tiles_128x64, sm_count)
            if split_k > 1:
                return 128, 64, split_k, swizzle_log2
        elif M <= 192:
            target_s = (
                (sm_count // tiles_96)
                if tiles_96 >= 20
                else ((sm_count + tiles_96 - 1) // max(1, tiles_96))
            )
            split_k = _even_split_k(target_s, max_s, k_blocks, tiles_96, sm_count)
            if split_k > 1:
                return 96, 128, split_k, swizzle_log2
        else:
            target_s = (
                (sm_count // tiles_128)
                if tiles_128 >= 20
                else ((sm_count + tiles_128 - 1) // max(1, tiles_128))
            )
            split_k = _even_split_k(target_s, max_s, k_blocks, tiles_128, sm_count)
            if split_k > 1:
                return 128, 128, split_k, swizzle_log2

    if n128_ok:
        if M >= 2048 and tiles_256 * 2 >= 3 * sm_count:
            return 256, 128, 1, swizzle_log2
        if M > 128 and tiles_128 > sm_count and tiles_160 <= sm_count and tiles_160 * 4 >= sm_count * 3:
            return 160, 128, 1, swizzle_log2
        if 128 < M <= 192 and tiles_128 <= sm_count and tiles_96 <= sm_count and tiles_96 * 4 >= sm_count * 3:
            return 96, 128, 1, swizzle_log2
        if 128 < M < 2048 and tiles_n128 >= 96:
            w96 = ((M + 95) // 96) * 96 - M
            w128 = ((M + 127) // 128) * 128 - M
            w160 = ((M + 159) // 160) * 160 - M
            sk_rescue_128 = (
                sk_ok
                and k_blocks >= 16
                and sm_count < tiles_128
                and tiles_128 * 100 < sm_count * 124
            )
            if w160 <= w128 and w160 <= w96 and not (sk_rescue_128 and tiles_160 > sm_count):
                return 160, 128, 1, swizzle_log2
            if w128 <= w96 or (sk_rescue_128 and tiles_96 > sm_count):
                return 128, 128, 1, swizzle_log2
            return 96, 128, 1, swizzle_log2
        if 64 < M <= 96 and tiles_32x128 * ratio_den >= sm_count * ratio_num and tiles_32x128 <= sm_count:
            return 32, 128, 1, swizzle_log2

        min_kb_sk = 8 if M >= 1024 else 32
        under_sk_k = (
            min(4, sm_count // max(1, tiles_128), k_blocks // 8)
            if (sk_ok and k_blocks >= min_kb_sk)
            else 1
        )
        eff_tiles_128 = tiles_128 * max(1, under_sk_k)

        if (
            (M > 128 or (M >= 96 and tiles_64 > sm_count))
            and under_sk_k <= 1
            and tiles_128 < sm_count
            and tiles_64x128 * ratio_den >= sm_count * ratio_num
            and tiles_64x128 <= sm_count
        ):
            return 64, 128, 1, swizzle_log2
        if 64 < M <= 96 and under_sk_k <= 1 and tiles_96 * ratio_den >= sm_count * ratio_num and tiles_96 <= sm_count:
            return 96, 128, 1, swizzle_log2
        if (M >= 128 or (M >= 96 and tiles_64 > sm_count)) and eff_tiles_128 * ratio_den >= sm_count * ratio_num:
            return 128, 128, 1, swizzle_log2

    if (M >= 256 and tiles_128x64 * ratio_den >= sm_count * ratio_num) or (M >= 128 and tiles_64 > sm_count):
        return 128, 64, 1, swizzle_log2
    if (M >= 128 and tiles_64 * ratio_den >= sm_count * ratio_num) or (M >= 64 and tiles_32 > sm_count):
        return 64, 64, 1, swizzle_log2

    if (
        bi != 0
        or cfg.disable_streamk
        or force == 1
        or k_blocks < min_kb
        or tiles_32 * ratio_den >= sm_count * ratio_num
        or (M >= 16 and tiles_32 >= 32)
    ):
        if M <= 128 or tiles_64 * ratio_den < sm_count * ratio_num:
            return 32, 64, 1, swizzle_log2
        return 64, 64, 1, swizzle_log2

    # Tiny tile count (e.g. M <= 32, N <= 1024): single-launch 16x64 avoids 2nd-kernel reduce overhead for medium K
    if M <= 32 and k_blocks <= 16 and tiles_n64 >= 6:
        return 16, 64, 1, swizzle_log2

    use_32x64_sk = M <= 32
    sk_tiles = tiles_32 if use_32x64_sk else tiles_64
    target_s = (sm_count // sk_tiles) if sk_tiles >= 20 else ((sm_count + sk_tiles - 1) // max(1, sk_tiles))
    split_k = _even_split_k(target_s, max_s, k_blocks, sk_tiles, sm_count)
    if split_k > 1:
        return (32, 64, split_k, swizzle_log2) if use_32x64_sk else (64, 64, split_k, swizzle_log2)
    return 32, 64, 1, swizzle_log2


@cached_planner(maxsize=4096)
def _plan_sm120_dense_cached(
    M: int,
    N: int,
    K: int,
    dtype: str,
    has_bias: bool,
    has_res: bool,
    act_code: int,
    quantized: bool,
    bf16x: bool,
    weights_ready: bool,
    allow_smallm: bool,
    tma_align_ok: bool,
    has_cascade_force: bool,
    smallm_route: str,
    disable_streamk: bool,
    static_cfg: tuple[int, ...],
    from_bf16x: bool,
) -> LaunchPlan:
    """Pure scalar-keyed cached SM120/SM121 LaunchPlan builder (single source of truth)."""
    (
        sm_count,
        sm_minor,
        smallm_m_max,
        pdl_smallm,
        pdl_mxfp8,
        pdl_bsfp8,
        bi_mxfp8,
        force_mxfp8,
        bi_bsfp8,
        force_bsfp8,
    ) = static_cfg
    sm = max(1, sm_count)
    arch = "sm_121a" if sm_minor >= 1 else "sm_120a"
    epi = epilogue_label(has_bias, has_res, act_code, quantized=quantized)
    ctx = DeviceContext(0, 12, sm_minor, sm, 101376, arch)

    if dtype == "bf16":
        tiles_m = (M + 63) // 64
        tiles_n = (N + 127) // 128
        fam_cfg = get_tuning_table(12)["families"]["dense_bsfp8"]
        swizzle_log2 = max(0, int(fam_cfg.get("raster_swizzle_log2", 0)))
        return LaunchPlan(
            arch=arch,
            op_family="sm120.bf16",
            kernel_id="dense_bf16_sm120",
            grid=(max(1, tiles_m * tiles_n), 1, 1),
            cluster=(1, 1, 1),
            tile=(64, 128, 32),
            split_k=1,
            input_layout="bf16_row_major",
            output_layout="bf16_row_major",
            workspace=ZERO_WORKSPACE,
            pdl=bool(pdl_bsfp8),
            weights_ready=bool(weights_ready),
            epilogue=epi,
            extra=(("swizzle_log2", swizzle_log2), ("pdl_flag", pdl_bsfp8)),
        )

    if dtype == "bsfp8":
        if tma_align_ok and (N & 63) == 0 and K >= 128:
            tm, tn, split_k, swizzle_log2 = plan_bsfp8_tma_dense(M, N, K, ctx)
            tiles_m = (M + tm - 1) // tm
            tiles_n = max(1, N // tn)
            k_blocks = K // 128
            sk_ok = (bi_bsfp8 == 0) and (not disable_streamk) and (force_bsfp8 != 1)
            if split_k == 1:
                if tm in (256, 128) and tn == 128:
                    total_tiles = tiles_m * tiles_n
                    min_kb_sk = 8 if M >= 1024 else 32
                    under_k = (
                        min(4, sm // max(1, total_tiles), k_blocks // 8)
                        if (sk_ok and k_blocks >= min_kb_sk)
                        else 1
                    )
                    if total_tiles < sm and sk_ok and k_blocks >= min_kb_sk and under_k >= 2:
                        dp_tiles, sk_tiles, grid_x = 0, total_tiles, total_tiles * under_k
                    else:
                        dp_tiles, sk_tiles, grid_x = plan_hybrid_sk(total_tiles, k_blocks, sm, bi_bsfp8, not sk_ok)
                    kname = "dense_bsfp8_256x128_sm120" if tm == 256 else "dense_bsfp8_128x128_sm120"
                    slot_bytes = 131072 if tm == 256 else 65536
                    ws = (
                        WorkspaceSpec(grid_x * slot_bytes, 256, False, True, False)
                        if sk_tiles > 0
                        else ZERO_WORKSPACE
                    )
                    return LaunchPlan(
                        arch=arch,
                        op_family="sm120.fp8",
                        kernel_id=kname,
                        grid=(grid_x, 1, 1),
                        cluster=(1, 1, 1),
                        tile=(tm, tn, 128),
                        split_k=1,
                        input_layout="bsfp8_1x128_ue8m0_packed",
                        output_layout="bf16_row_major",
                        workspace=ws,
                        pdl=bool(pdl_bsfp8),
                        weights_ready=bool(weights_ready),
                        epilogue=epi,
                        extra=(
                            ("dp_tiles", dp_tiles),
                            ("sk_tiles", sk_tiles),
                            ("swizzle_log2", swizzle_log2),
                            ("pdl_flag", pdl_bsfp8),
                        ),
                    )
                grid_x = tiles_m * tiles_n
                kname = _BSFP8_DP_KERNELS[(tm, tn)]
                return LaunchPlan(
                    arch=arch,
                    op_family="sm120.fp8",
                    kernel_id=kname,
                    grid=(grid_x, 1, 1),
                    cluster=(1, 1, 1),
                    tile=(tm, tn, 128),
                    split_k=1,
                    input_layout="bsfp8_1x128_ue8m0_packed",
                    output_layout="bf16_row_major",
                    workspace=ZERO_WORKSPACE,
                    pdl=bool(pdl_bsfp8),
                    weights_ready=bool(weights_ready),
                    epilogue=epi,
                    extra=(("swizzle_log2", swizzle_log2), ("pdl_flag", pdl_bsfp8)),
                )
            grid_x = tiles_m * tiles_n
            sk_kn = _BSFP8_SPLITK_KERNELS[(tm, tn)]
            ws = WorkspaceSpec(split_k * M * N * 2, 256, False, True, True)
            return LaunchPlan(
                arch=arch,
                op_family="sm120.fp8",
                kernel_id=sk_kn,
                grid=(grid_x, 1, 1),
                cluster=(1, 1, 1),
                tile=(tm, tn, 128),
                split_k=split_k,
                input_layout="bsfp8_1x128_ue8m0_packed",
                output_layout="bf16_row_major",
                workspace=ws,
                pdl=bool(pdl_bsfp8),
                weights_ready=bool(weights_ready),
                epilogue=epi,
                extra=(
                    ("reduce_kernel", "dense_splitk_reduce_bf16p_sm120"),
                    ("swizzle_log2", swizzle_log2),
                    ("pdl_flag", pdl_bsfp8),
                ),
            )
        split_k, swizzle_log2, pdl_v = compute_split_k(M, N, K, 64, 128, "dense_bsfp8", ctx)
        grid_x = ((M + 63) // 64) * ((N + 127) // 128)
        if split_k == 1:
            return LaunchPlan(
                arch=arch,
                op_family="sm120.fp8",
                kernel_id="dense_bsfp8_sm120",
                grid=(grid_x, 1, 1),
                cluster=(1, 1, 1),
                tile=(64, 128, 128),
                split_k=1,
                input_layout="bsfp8_1x128_ue8m0_packed",
                output_layout="bf16_row_major",
                workspace=ZERO_WORKSPACE,
                pdl=bool(pdl_v),
                weights_ready=bool(weights_ready),
                epilogue=epi,
                extra=(("swizzle_log2", swizzle_log2), ("pdl_flag", pdl_v)),
            )
        ws = WorkspaceSpec(split_k * M * N * 4, 256, False, True, True)
        return LaunchPlan(
            arch=arch,
            op_family="sm120.fp8",
            kernel_id="dense_bsfp8_splitk_sm120",
            grid=(grid_x, 1, 1),
            cluster=(1, 1, 1),
            tile=(64, 128, 128),
            split_k=split_k,
            input_layout="bsfp8_1x128_ue8m0_packed",
            output_layout="bf16_row_major",
            workspace=ws,
            pdl=bool(pdl_v),
            weights_ready=bool(weights_ready),
            epilogue=epi,
            extra=(
                ("reduce_kernel", "dense_splitk_reduce_bf16_sm120"),
                ("swizzle_log2", swizzle_log2),
                ("pdl_flag", pdl_v),
            ),
        )

    # MXFP8 and packed MXFP4 share the small-M wave planner and tuning knobs.
    fp4 = dtype == "mxfp4"
    use_smallm = False
    if allow_smallm and not quantized and bi_mxfp8 == 0 and not has_cascade_force and smallm_route != "off":
        if 1 <= M <= smallm_m_max:
            if smallm_route == "on" or (fp4 and M <= 8):
                use_smallm = True
            else:
                rules = _sm120_smallm_rules_cached(M, N, K, sm, has_cascade_force, smallm_route)
                use_smallm = bool(rules[1 if bf16x else 0])

    if use_smallm:
        sp = _plan_smallm_launch(M, N, K, sm, fp4_weights=fp4)
        if fp4:
            kname = (_SMALLM_BF16X_FP4_KERNELS if bf16x else _SMALLM_PREQUANT_FP4_KERNELS)[sp.variant]
        else:
            kname = _SMALLM_BF16X_KERNELS[sp.variant] if bf16x else _SMALLM_PREQUANT_KERNELS[sp.variant]
        pdl_v = 0 if (not weights_ready) else pdl_smallm
        tile_m = 8 if sp.variant.startswith("m8") else (16 if sp.variant.startswith("m16") else 64)
        return LaunchPlan(
            arch=arch,
            op_family="sm120.smallm",
            kernel_id=kname,
            grid=(sp.grid_x, sp.grid_y, 1),
            cluster=(1, 1, 1),
            tile=(tile_m, 16 * sp.rt, 128),
            split_k=1,
            input_layout="bf16_row_major" if bf16x else "mxfp8_1x32_ue8m0_colmajor",
            output_layout="bf16_row_major",
            workspace=ZERO_WORKSPACE,
            pdl=bool(pdl_v),
            weights_ready=bool(weights_ready),
            epilogue=epi,
            extra=(
                ("variant", sp.variant),
                ("smem", sp.smem),
                ("pdl_flag", pdl_v),
            ),
        )

    if fp4:
        return _plan_mxfp4(
            M, N, K, sm, arch, epi, quantized, bi_mxfp8, force_mxfp8,
            disable_streamk, pdl_mxfp8 if weights_ready else 0, weights_ready,
        )

    # A BF16 input can reach the prequantized launcher via a separate
    # quantization step. Retain its original tiling in that case too.
    tm, tn, stages, min_blocks, split_k, swizzle_log2, pdl_v = plan_mxfp8_dense(
        M, N, K, ctx, plain_prequant=not (bf16x or from_bf16x or quantized or has_bias or has_res or act_code),
    )
    out_layout = "mxfp8_1x32_ue8m0_colmajor" if quantized else "bf16_row_major"
    if split_k == 1:
        tm_eff = 128 if (quantized and tm == 256) else tm
        tiles_m = (M + tm_eff - 1) // tm_eff
        tiles_n = max(1, N // tn)
        if tm_eff in (256, 128) and tn == 128:
            dp_tiles, sk_tiles, grid_x = plan_hybrid_sk(
                tiles_m * tiles_n, K // 128, sm, bi_mxfp8, disable_streamk or (force_mxfp8 == 1)
            )
            if sk_tiles > 0:
                sk_p0, sk_p1, sk_p2, sk_p3 = plan_sk_boundary_split(sk_tiles, K // 128, grid_x)
            else:
                sk_p0 = sk_p1 = sk_p2 = sk_p3 = 0
            if quantized:
                kname = "dense_mxfp8_quant_sm120"
                slot_bytes = 65536
            elif tm_eff == 256:
                kname = "dense_mxfp8_bf16_256x128_sm120"
                slot_bytes = 131072
            else:
                kname = "dense_mxfp8_bf16_sm120"
                slot_bytes = 65536
            ws = (
                WorkspaceSpec(grid_x * slot_bytes, 256, False, True, False)
                if sk_tiles > 0
                else ZERO_WORKSPACE
            )
            return LaunchPlan(
                arch=arch,
                op_family="sm120.mxfp8",
                kernel_id=kname,
                grid=(grid_x, 1, 1),
                cluster=(1, 1, 1),
                tile=(tm_eff, tn, 128),
                split_k=1,
                input_layout="mxfp8_1x32_ue8m0_colmajor",
                output_layout=out_layout,
                workspace=ws,
                pdl=bool(pdl_v),
                weights_ready=bool(weights_ready),
                epilogue=epi,
                extra=(
                    ("stages", stages),
                    ("min_blocks", min_blocks),
                    ("dp_tiles", dp_tiles),
                    ("sk_tiles", sk_tiles),
                    ("sk_p0", sk_p0),
                    ("sk_p1", sk_p1),
                    ("sk_p2", sk_p2),
                    ("sk_p3", sk_p3),
                    ("swizzle_log2", swizzle_log2),
                    ("pdl_flag", pdl_v),
                ),
            )
        grid_x = tiles_m * tiles_n
        if quantized:
            kname = (
                "dense_mxfp8_quant_32x64_bk128_sm120"
                if (tm_eff == 32 and tn == 64 and min_blocks == 1)
                else _MXFP8_DP_QUANT_KERNELS[(tm_eff, tn)]
            )
        else:
            kname = (
                "dense_mxfp8_bf16_32x64_bk128_sm120"
                if (tm_eff == 32 and tn == 64 and min_blocks == 1)
                else _MXFP8_DP_BF16_KERNELS[(tm_eff, tn)]
            )
        return LaunchPlan(
            arch=arch,
            op_family="sm120.mxfp8",
            kernel_id=kname,
            grid=(grid_x, 1, 1),
            cluster=(1, 1, 1),
            tile=(tm_eff, tn, 128),
            split_k=1,
            input_layout="mxfp8_1x32_ue8m0_colmajor",
            output_layout=out_layout,
            workspace=ZERO_WORKSPACE,
            pdl=bool(pdl_v),
            weights_ready=bool(weights_ready),
            epilogue=epi,
            extra=(
                ("stages", stages),
                ("min_blocks", min_blocks),
                ("swizzle_log2", swizzle_log2),
                ("pdl_flag", pdl_v),
            ),
        )

    tiles_m = (M + tm - 1) // tm
    tiles_n = max(1, N // tn)
    grid_x = tiles_m * tiles_n
    sk_kname = _MXFP8_SPLITK_KERNELS[(tm, tn)]
    red_kname = "dense_splitk_reduce_quant_sm120" if quantized else "dense_splitk_reduce_bf16_sm120"
    ws = WorkspaceSpec(split_k * M * N * 4, 256, False, True, True)
    return LaunchPlan(
        arch=arch,
        op_family="sm120.mxfp8",
        kernel_id=sk_kname,
        grid=(grid_x, 1, 1),
        cluster=(1, 1, 1),
        tile=(tm, tn, 128),
        split_k=split_k,
        input_layout="mxfp8_1x32_ue8m0_colmajor",
        output_layout=out_layout,
        workspace=ws,
        pdl=bool(pdl_v),
        weights_ready=bool(weights_ready),
        epilogue=epi,
        extra=(
            ("stages", stages),
            ("min_blocks", min_blocks),
            ("reduce_kernel", red_kname),
            ("swizzle_log2", swizzle_log2),
            ("pdl_flag", pdl_v),
        ),
    )


def plan_sm120_dense(
    M: int,
    N: int,
    K: int,
    *,
    ctx: DeviceContext,
    dtype: str = "mxfp8",
    has_bias: bool = False,
    has_res: bool = False,
    act_code: int = 0,
    quantized: bool = False,
    bf16x: bool = False,
    weights_ready: bool = True,
    allow_smallm: bool = True,
    tma_align_ok: bool = True,
) -> LaunchPlan:
    """Return the cached SM120/SM121 LaunchPlan for (M, N, K, dtype, epilogue, weights_ready)."""
    cfg = get_config()
    tuning = get_tuning_table(12)
    fams = tuning["families"]
    force_ks = parse_force_ksplit()
    bi_mx, force_mx = resolve_force_and_bi(fams["dense_mxfp8"], force_override=force_ks, arch_major=12)
    bi_bs, force_bs = resolve_force_and_bi(fams["dense_bsfp8"], force_override=force_ks, arch_major=12)
    static_cfg = (
        max(1, int(ctx.sm_count)),
        int(ctx.sm_minor),
        int(tuning["host_family_select"]["smallm_m_max"]),
        dense_pdl_flag(fams["dense_smallm"]),
        dense_pdl_flag(fams["dense_mxfp8"]),
        dense_pdl_flag(fams["dense_bsfp8"]),
        int(bi_mx),
        int(force_mx),
        int(bi_bs),
        int(force_bs),
    )
    return _plan_sm120_dense_cached(
        int(M),
        int(N),
        int(K),
        str(dtype),
        bool(has_bias),
        bool(has_res),
        int(act_code),
        bool(quantized),
        bool(bf16x),
        bool(weights_ready),
        bool(allow_smallm),
        bool(tma_align_ok),
        bool(cfg.has_cascade_force),
        str(cfg.smallm_route),
        bool(cfg.disable_streamk),
        static_cfg,
        False,  # No preceding BF16 fallback in the standalone planner.
    )


class DenseSM120(DenseBase):
    """Blackwell (sm_120a / sm_121) dense MXFP8, small-M decode, BSFP8, and BF16 launchers."""

    def __init__(self, ctx: DeviceContext) -> None:
        super().__init__(ctx)
        tuning = get_tuning_table(12)
        fams = tuning["families"]
        sm_minor = int(ctx.sm_minor)
        smallm_m_max = int(tuning["host_family_select"]["smallm_m_max"])
        pdl_sm = 1 if int(fams["dense_smallm"].get("pdl_enabled", 1)) != 0 else 0
        pdl_mx = 1 if int(fams["dense_mxfp8"].get("pdl_enabled", 1)) != 0 else 0
        pdl_bs = 1 if int(fams["dense_bsfp8"].get("pdl_enabled", 1)) != 0 else 0
        bi_mx = 1 if int(fams["dense_mxfp8"].get("batch_invariant", 0)) != 0 else 0
        force_mx = -1 if bi_mx else int(fams["dense_mxfp8"].get("force_route", -1))
        bi_bs = 1 if int(fams["dense_bsfp8"].get("batch_invariant", 0)) != 0 else 0
        force_bs = -1 if bi_bs else int(fams["dense_bsfp8"].get("force_route", -1))
        self._static_pdl_on = (
            self.sm_count, sm_minor, smallm_m_max, pdl_sm, pdl_mx, pdl_bs, bi_mx, force_mx, bi_bs, force_bs,
        )
        self._static_pdl_off = (
            self.sm_count, sm_minor, smallm_m_max, 0, 0, 0, bi_mx, force_mx, bi_bs, force_bs,
        )

    def plan(
        self,
        M: int,
        N: int,
        K: int,
        *,
        dtype: str = "mxfp8",
        has_bias: bool = False,
        has_res: bool = False,
        act_code: int = 0,
        quantized: bool = False,
        bf16x: bool = False,
        weights_ready: bool = True,
        _from_bf16x: bool = False,
    ) -> LaunchPlan:
        cfg = get_config()
        if cfg.force_ksplit is not None:
            return plan_sm120_dense(
                M, N, K, ctx=self.ctx, dtype=dtype, has_bias=has_bias, has_res=has_res,
                act_code=act_code, quantized=quantized, bf16x=bf16x, weights_ready=weights_ready,
            )
        return _plan_sm120_dense_cached(
            M,
            N,
            K,
            dtype,
            has_bias,
            has_res,
            act_code,
            quantized,
            bf16x,
            weights_ready,
            True,
            True,
            cfg.has_cascade_force,
            cfg.smallm_route,
            cfg.disable_streamk,
            self._static_pdl_on if cfg.pdl_enabled else self._static_pdl_off,
            _from_bf16x,
        )

    def _launch_smallm_bf16x(
        self,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor],
        residual: Optional[torch.Tensor],
        has_bias: int,
        has_res: int,
        act_code: int,
        M: int,
        N: int,
        K: int,
        weights_copied: bool = False,
    ) -> torch.Tensor:
        dev = x.device
        y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else dummy_u16(dev)
        r_u16 = residual.view(torch.uint16).view(-1) if residual is not None else dummy_u16(dev)
        # No PDL when W / SW were copied for this call (pre-wait weight reads).
        pdl = 0 if weights_copied else dense_pdl_flag(get_tuning_table(12)["families"]["dense_smallm"])
        plan = _plan_smallm_launch(M, N, K, self.sm_count)
        kname = _SMALLM_BF16X_KERNELS[plan.variant]

        with device_guard(dev):
            common_args = (
                x.view(-1).view(torch.int64),
                w_fp8.view(torch.uint8).view(-1),
                raw_flat_i32(sw_int32),
                b_u16,
                r_u16,
                y.view(torch.uint16).view(-1),
                M,
                N,
                K,
                has_bias,
                has_res,
                act_code,
            )
            if plan.variant.startswith("m8"):
                get_kernel(kname, 12)(*common_args, plan.grid_x, pdl)
            else:
                get_kernel(kname, 12)(*common_args, plan.grid_x, plan.grid_y, pdl)
        return y

    def _launch_bsfp8_gemm(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sx_i32: torch.Tensor,
        sw_i32: torch.Tensor,
        M: int,
        N: int,
        K: int,
    ) -> torch.Tensor:
        dev = x_fp8.device
        y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        sx_stride = int(sx_i32.shape[0])
        sw_stride = int(sw_i32.shape[0])
        sx_flat = raw_flat_i32(sx_i32)
        sw_flat = raw_flat_i32(sw_i32)

        fam_cfg = get_tuning_table(12)["families"]["dense_bsfp8"]
        cfg = get_config()
        bi, force = resolve_force_and_bi(fam_cfg, force_override=parse_force_ksplit(), arch_major=12)
        k_blocks = K // 128
        sk_ok = (bi == 0) and (not cfg.disable_streamk) and (force != 1)
        max_s = int(fam_cfg["splitk_max_s"])

        tma_align_ok = (
            k_blocks >= 1
            and (sx_stride & 3) == 0
            and (sw_stride & 3) == 0
            and x_fp8.is_contiguous()
            and w_fp8.is_contiguous()
            and (x_fp8.data_ptr() & 15) == 0
            and (w_fp8.data_ptr() & 15) == 0
            and (sx_flat.data_ptr() & 15) == 0
            and (sw_flat.data_ptr() & 15) == 0
        )

        if tma_align_ok and (N & 63) == 0:
            tm, tn, split_k, swizzle_log2 = plan_bsfp8_tma_dense(M, N, K, self.ctx)
            pdl = dense_pdl_flag(fam_cfg)
            tiles_m = (M + tm - 1) // tm
            tiles_n = N // tn
            with device_guard(dev):
                if split_k == 1:
                    if tm in (256, 128) and tn == 128:
                        total_tiles = tiles_m * tiles_n
                        min_kb_sk = 8 if M >= 1024 else 32
                        under_k = (
                            min(4, self.sm_count // max(1, total_tiles), k_blocks // 8)
                            if (sk_ok and k_blocks >= min_kb_sk)
                            else 1
                        )
                        if total_tiles < self.sm_count and sk_ok and k_blocks >= min_kb_sk and under_k >= 2:
                            dp_tiles, sk_tiles, grid_x = 0, total_tiles, total_tiles * under_k
                        else:
                            dp_tiles, sk_tiles, grid_x = plan_hybrid_sk(
                                total_tiles, k_blocks, self.sm_count, bi, not sk_ok
                            )
                        if tm == 256:
                            kname = "dense_bsfp8_256x128_sm120"
                            slot_bytes = 131072
                        else:
                            kname = "dense_bsfp8_128x128_sm120"
                            slot_bytes = 65536
                        if sk_tiles > 0:
                            partials = alloc_workspace(grid_x * slot_bytes, dev).view(torch.float32)
                            flags = streamk_flags_i32(dev, grid_x)
                        else:
                            partials = dummy_f32(dev)
                            flags = dummy_i32(dev)
                        get_kernel(kname, 12)(
                            x_fp8.view(torch.uint8).view(M, K),
                            w_fp8.view(torch.uint8).view(N, K),
                            sx_flat,
                            sw_flat,
                            y.view(torch.uint16).view(-1),
                            partials,
                            flags,
                            M,
                            N,
                            K,
                            sx_stride,
                            sw_stride,
                            swizzle_log2,
                            dp_tiles,
                            sk_tiles,
                            grid_x,
                            pdl,
                        )
                    else:
                        grid_x = tiles_m * tiles_n
                        kname = _BSFP8_DP_KERNELS[(tm, tn)]
                        get_kernel(kname, 12)(
                            x_fp8.view(torch.uint8).view(M, K),
                            w_fp8.view(torch.uint8).view(N, K),
                            sx_flat,
                            sw_flat,
                            y.view(torch.uint16).view(-1),
                            M,
                            N,
                            K,
                            sx_stride,
                            sw_stride,
                            swizzle_log2,
                            grid_x,
                            pdl,
                        )
                else:
                    grid_x = tiles_m * tiles_n
                    sk_kn = _BSFP8_SPLITK_KERNELS[(tm, tn)]
                    partials = alloc_workspace(split_k * M * N * 2, dev).view(torch.uint16)
                    get_kernel(sk_kn, 12)(
                        x_fp8.view(torch.uint8).view(M, K),
                        w_fp8.view(torch.uint8).view(N, K),
                        sx_flat,
                        sw_flat,
                        partials,
                        M,
                        N,
                        K,
                        sx_stride,
                        sw_stride,
                        split_k,
                        swizzle_log2,
                        grid_x,
                        pdl,
                    )
                    red_work = (M * N) >> 3
                    red_ctas = min(max(1, (red_work + 255) // 256), self.sm_count * 16)
                    dummy = dummy_u16(dev)
                    get_kernel("dense_splitk_reduce_bf16p_sm120", 12)(
                        partials,
                        dummy,
                        dummy,
                        y.view(torch.uint16).view(-1),
                        M,
                        N,
                        split_k,
                        0,
                        0,
                        0,
                        red_ctas,
                        pdl,
                    )
            return y

        split_k, swizzle_log2, pdl = compute_split_k(M, N, K, 64, 128, "dense_bsfp8", self.ctx)
        tiles_m = (M + 63) // 64
        tiles_n = (N + 127) // 128
        grid_x = tiles_m * tiles_n

        with device_guard(dev):
            if split_k == 1:
                get_kernel("dense_bsfp8_sm120", 12)(
                    x_fp8.view(torch.uint8).view(-1),
                    w_fp8.view(torch.uint8).view(-1),
                    sx_flat,
                    sw_flat,
                    y.view(torch.uint16).view(-1),
                    M,
                    N,
                    K,
                    sx_stride,
                    sw_stride,
                    swizzle_log2,
                    grid_x,
                    pdl,
                )
            else:
                partials = alloc_workspace(split_k * M * N * 4, dev).view(torch.float32)
                get_kernel("dense_bsfp8_splitk_sm120", 12)(
                    x_fp8.view(torch.uint8).view(-1),
                    w_fp8.view(torch.uint8).view(-1),
                    sx_flat,
                    sw_flat,
                    partials,
                    M,
                    N,
                    K,
                    sx_stride,
                    sw_stride,
                    split_k,
                    swizzle_log2,
                    grid_x,
                    pdl,
                )
                elems_per_thread = 8 if (N % 8 == 0) else (2 if (N % 2 == 0) else 1)
                red_work = (M * N + elems_per_thread - 1) // elems_per_thread
                red_ctas = min(max(1, (red_work + 255) // 256), self.sm_count * 16)
                dummy = dummy_u16(dev)
                get_kernel("dense_splitk_reduce_bf16_sm120", 12)(
                    partials,
                    dummy,
                    dummy,
                    y.view(torch.uint16).view(-1),
                    M,
                    N,
                    split_k,
                    0,
                    0,
                    0,
                    red_ctas,
                    pdl,
                )
        return y

    def linear_mxfp4_raw(
        self, x_fp8: torch.Tensor, w_u8: torch.Tensor, sx_int32: torch.Tensor, sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor], residual: Optional[torch.Tensor], has_bias: int, has_res: int,
        act_code: int, M: int, N: int, K: int,
    ) -> torch.Tensor:
        return self._launch_mxfp4(
            x_fp8, w_u8, sx_int32, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K,
            quantized=False,
        )

    def linear_mxfp4_quantized_raw(
        self, x_fp8: torch.Tensor, w_u8: torch.Tensor, sx_int32: torch.Tensor, sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor], has_bias: int, act_code: int, M: int, N: int, K: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._launch_mxfp4(
            x_fp8, w_u8, sx_int32, sw_int32, bias, None, has_bias, 0, act_code, M, N, K, quantized=True,
        )

    def linear_mxfp4_bf16x(
        self, x: torch.Tensor, w_u8: torch.Tensor, sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor] = None, residual: Optional[torch.Tensor] = None, act: int = 0,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_mxfp4_bf16x"
        if x.dtype != torch.bfloat16 or x.ndim != 2 or not x.is_contiguous():
            raise ValueError(f"{op}: expected contiguous BF16 x[M,K]")
        M, K = x.shape
        N = w_u8.shape[0]
        require_bf16_vector_aligned(x, M, K, 8, op, "x")
        hb, hr, act_code = _validate_dense_epilogue(op, bias, residual, act, M, N, x.device)
        return self._launch_mxfp4(
            x, w_u8, None, sw_int32, bias, residual, hb, hr, act_code, M, N, K, quantized=False,
        )

    def _launch_mxfp4(
        self, x: torch.Tensor, w_u8: torch.Tensor, sx_int32: Optional[torch.Tensor], sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor], residual: Optional[torch.Tensor], has_bias: int, has_res: int,
        act_code: int, M: int, N: int, K: int, *, quantized: bool,
    ):
        """Launch native W4A8. Only the activation operand may require quantization."""
        dev = x.device
        op = "fish_scales_ops::linear_mxfp4"
        if K % 128 or N % (128 if quantized else 16):
            raise ValueError(f"{op}: K must be 128-aligned, N 16-aligned (128 for quantized output)")
        if w_u8.dtype != torch.uint8 or w_u8.shape != (N, K // 2):
            raise ValueError(f"{op}: expected packed uint8 weight [N,K/2]")
        if w_u8.device != dev or sw_int32.device != dev or (sx_int32 is not None and sx_int32.device != dev):
            raise ValueError(f"{op}: all tensors must be on {dev}")
        m_pad = (M + 3) & ~3
        if M == 0 or N == 0:
            if quantized:
                return x.new_empty((M, N), dtype=torch.float8_e4m3fn), x.new_empty((N // 128, m_pad), dtype=torch.int32).t()
            return x.new_empty((M, N), dtype=torch.bfloat16)
        if K == 0:
            y = _zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
            return quantize_1x32_packed(y, True) if quantized else y
        sw = _packed_scale_matrix(sw_int32, N, K // 128, "sw_int32", allow_copy=True)
        w = w_u8.contiguous()
        require_tma_aligned(w, op, "w_u8")
        require_tma_aligned(sw, op, "sw_int32")
        weights_ready = w is w_u8 and (sw is sw_int32 or sw.data_ptr() == sw_int32.data_ptr())
        bf16x = sx_int32 is None
        if bf16x and x.data_ptr() % 16:
            x, sx_int32 = quantize_1x32_packed(x, True)
            bf16x = False
        plan = self.plan(
            M, N, K, dtype="mxfp4", has_bias=bool(has_bias), has_res=bool(has_res), act_code=act_code,
            quantized=quantized, bf16x=bf16x, weights_ready=weights_ready,
        )
        smallm = plan.op_family == "sm120.smallm"
        if bf16x and not smallm:
            x, sx_int32 = quantize_1x32_packed(x, True)
        x = x.contiguous()
        if sx_int32 is not None:
            sx = _packed_scale_matrix(sx_int32, m_pad, K // 128, "sx_int32", allow_copy=True)
            require_tma_aligned(x, op, "x")
            require_tma_aligned(sx, op, "sx_int32")
            sx = raw_flat_i32(sx)
        sw = raw_flat_i32(sw)
        b = bias.view(torch.uint16).view(-1) if bias is not None else dummy_u16(dev)
        r = residual.view(torch.uint16).view(-1) if residual is not None else dummy_u16(dev)
        grid, pdl = plan.grid[0], int(plan.pdl)
        with device_guard(dev):
            launch = get_kernel(plan.kernel_id, 12)
            if quantized:
                y = x.new_empty((M, N), dtype=torch.float8_e4m3fn)
                sy = x.new_empty((N // 128, m_pad), dtype=torch.int32)
                output = (b, y.view(torch.uint8).view(-1), sy.view(-1))
                epi = (has_bias, act_code)
            else:
                y = x.new_empty((M, N), dtype=torch.bfloat16)
                output = (b, r, y.view(torch.uint16).view(-1))
                epi = (has_bias, has_res, act_code)

            if smallm:
                coords = (grid,) if plan.get_extra("variant").startswith("m8") else (grid, plan.grid[1])
                if bf16x:
                    launch(x.view(-1).view(torch.int64), w.view(-1), sw, *output, M, N, K, *epi, *coords, pdl)
                else:
                    launch(x.view(torch.uint8).view(-1), sx, w.view(-1), sw, *output, M, N, K, m_pad, *epi, *coords, pdl)
                return y

            operands = (x.view(torch.uint8).view(M, K), w.view(N, K // 2), sx, sw)
            swizzle = plan.get_extra("swizzle_log2")
            if plan.split_k > 1:
                partials = alloc_workspace(plan.workspace.size_bytes, dev).view(torch.float32)
                launch(*operands, partials, M, N, K, m_pad, plan.split_k, swizzle, grid, pdl)
                dims = (M, N, m_pad) if quantized else (M, N)
                chunks = (m_pad if quantized else M) * (N // 8)
                red_ctas = min(max(1, (chunks + 255) // 256), self.sm_count * 16)
                get_kernel(plan.get_extra("reduce_kernel"), 12)(
                    partials, *output, *dims, plan.split_k, *epi, red_ctas, pdl,
                )
            elif plan.get_extra("sk_tiles") is not None:
                sk = plan.get_extra("sk_tiles")
                partials = alloc_workspace(plan.workspace.size_bytes, dev).view(torch.float32) if sk else dummy_f32(dev)
                flags = streamk_flags_i32(dev, grid) if sk else dummy_i32(dev)
                launch(
                    *operands, *output, partials, flags, M, N, K, m_pad, *epi, swizzle,
                    plan.get_extra("dp_tiles"), sk, grid, pdl,
                )
            else:
                launch(*operands, *output, M, N, K, m_pad, *epi, swizzle, grid, pdl)
        return (y, sy.t()) if quantized else y

    def linear_mxfp8_raw(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sx_int32: torch.Tensor,
        sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor],
        residual: Optional[torch.Tensor],
        has_bias: int,
        has_res: int,
        act_code: int,
        M: int,
        N: int,
        K: int,
        *,
        _weights_copied: bool = False,
        _from_bf16x: bool = False,
        _strict_scales: bool = False,
    ) -> torch.Tensor:
        dev = x_fp8.device
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if K == 0:
            return _zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
        m_pad = (M + 3) & ~3
        kb = K >> 7
        sx = _packed_scale_matrix(sx_int32, m_pad, kb, "sx_int32", allow_copy=not _strict_scales)
        sw = _packed_scale_matrix(sw_int32, N, kb, "sw_int32", allow_copy=not _strict_scales)
        x = x_fp8.contiguous()
        # A singleton row can be contiguous with any pitch. TMA still needs
        # the canonical K-byte pitch, even when that stride is never traversed.
        if M == 1 and x.stride(0) != K:
            x = x.view(1, K)
        w = w_fp8.contiguous()
        # Small-M prefetches W/SW before griddepcontrol.wait. A copy by this
        # call (or the BF16-x caller) must disable PDL. A rank-only view is safe.
        weights_ready = not _weights_copied and w is w_fp8 and (
            sw is sw_int32 or sw.data_ptr() == sw_int32.data_ptr()
        )
        plan = self.plan(
            M, N, K, has_bias=bool(has_bias), has_res=bool(has_res),
            act_code=act_code, weights_ready=weights_ready, _from_bf16x=_from_bf16x,
        )
        y = x.new_empty((M, N), dtype=torch.bfloat16)
        b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else dummy_u16(dev)
        r_u16 = residual.view(torch.uint16).view(-1) if residual is not None else (
            b_u16 if bias is None else dummy_u16(dev)
        )

        # TVM-FFI reads the current stream at each launch. Only switch devices
        # when needed, including during capture on a non-current device.
        same_device = dev.type == "cuda" and torch.cuda.current_device() == dev.index
        with contextlib.nullcontext() if same_device else device_guard(dev):
            grid_x = plan.grid[0]
            pdl = int(plan.pdl)
            launch = get_kernel(plan.kernel_id, 12)
            if plan.op_family == "sm120.smallm":
                args = (x, sx, w, sw, b_u16, r_u16, y, M, N, K, m_pad, has_bias, has_res, act_code)
                if plan.get_extra("variant").startswith("m8"):
                    launch(*args, grid_x, pdl)
                else:
                    launch(*args, grid_x, plan.grid[1], pdl)
                return y

            swizzle = plan.get_extra("swizzle_log2")
            if plan.split_k > 1:
                # Split-K and its reducer share the flat ABI with other paths.
                partials = alloc_workspace(plan.workspace.size_bytes, dev).view(torch.float32)
                launch(
                    x.view(torch.uint8), w.view(torch.uint8), raw_flat_i32(sx), raw_flat_i32(sw),
                    partials, M, N, K, m_pad, plan.split_k, swizzle, grid_x, pdl,
                )
                elems_per_thread = 8 if (N % 8 == 0) else (2 if (N % 2 == 0) else 1)
                red_work = (M * N + elems_per_thread - 1) // elems_per_thread
                red_ctas = min(max(1, (red_work + 255) // 256), self.sm_count * 16)
                get_kernel(plan.get_extra("reduce_kernel"), 12)(
                    partials, b_u16, r_u16, y.view(torch.uint16).view(-1),
                    M, N, plan.split_k, has_bias, has_res, act_code, red_ctas, pdl,
                )
            elif plan.get_extra("sk_tiles") is None:
                launch(
                    x, w, sx, sw, b_u16, r_u16, y, M, N, K, m_pad,
                    has_bias, has_res, act_code, swizzle, grid_x, pdl,
                )
            else:
                params = plan.extra_dict()
                if params["sk_tiles"] > 0:
                    partials = alloc_workspace(plan.workspace.size_bytes, dev).view(torch.float32)
                    flags = streamk_flags_i32(dev, grid_x)
                else:
                    partials = dummy_f32(dev)
                    flags = dummy_i32(dev)
                launch(
                    x, w, sx, sw, b_u16, r_u16, y, partials, flags, M, N, K, m_pad,
                    has_bias, has_res, act_code, swizzle, params["dp_tiles"], params["sk_tiles"],
                    params["sk_p0"], params["sk_p1"], params["sk_p2"], params["sk_p3"], grid_x, pdl,
                )
        return y

    def linear_mxfp8_bf16x(
        self,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        act: int = 0,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_mxfp8_bf16x"
        if x.dtype != torch.bfloat16:
            raise RuntimeError(f"linear_mxfp8_bf16x: x must be bf16, got {x.dtype}")
        if w_fp8.dtype != torch.float8_e4m3fn:
            raise RuntimeError("linear_mxfp8_bf16x: w_fp8 must be float8_e4m3fn")
        if sw_int32.dtype != torch.int32:
            raise RuntimeError("linear_mxfp8_bf16x: sw must be int32 (packed UE8M0)")
        if x.dim() != 2 or w_fp8.dim() != 2:
            raise RuntimeError("linear_mxfp8_bf16x: x / w_fp8 must be 2D")
        if not x.is_contiguous():
            raise RuntimeError("linear_mxfp8_bf16x: x must be contiguous")

        M, K = int(x.shape[0]), int(x.shape[1])
        N = int(w_fp8.shape[0])
        if int(w_fp8.shape[1]) != K:
            raise RuntimeError("linear_mxfp8_bf16x: w.size(1) must match x.size(1)")
        if K % 128 != 0:
            raise RuntimeError("linear_mxfp8_bf16x: K must be a multiple of 128")
        if N % 128 != 0:
            raise RuntimeError("linear_mxfp8_bf16x: N must be a multiple of 128 (BlockScaled atom requires it)")

        require_bf16_vector_aligned(x, M, K, 8, op, "x")
        if M > 0:
            require_tma_aligned(w_fp8, op, "w_fp8")
            require_tma_aligned(sw_int32, op, "sw_int32")

        has_bias, has_res, act_code = _validate_dense_epilogue(op, bias, residual, act, M, N, x.device)
        dev = x.device
        if w_fp8.device != dev or sw_int32.device != dev:
            raise RuntimeError(f"{op}: all tensors must be on {dev}")
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if K == 0:
            return _zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
        sw_in = sw_int32
        _, sw_int32 = _validate_mxfp8_scales(op, None, sw_int32, M, N, K)

        w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        # W or SW copied by this op -> no PDL for the smallm launch (pre-wait weight reads), also on the raw fallback.
        weights_copied = (w_c is not w_fp8) or (sw_int32 is not sw_in)
        x_vec16 = (x.data_ptr() % 16 == 0)
        if x_vec16 and select_dense_family(M, N, K, bf16x=True, quantized=False, ctx=self.ctx) == "sm120.smallm":
            return self._launch_smallm_bf16x(
                x, w_c, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K,
                weights_copied=weights_copied,
            )

        # Quantize x (enforces 8B alignment contract via quantize_1x32_packed), then run linear_mxfp8_raw.
        x_q, sx = quantize_1x32_packed(x, True)
        return self.linear_mxfp8_raw(
            x_q, w_c, sx, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K,
            _weights_copied=weights_copied, _from_bf16x=True,
        )

    def linear_mxfp8_rmsnorm(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sx_int32: torch.Tensor,
        sw_int32: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        is_offset: int,
        out_bf16: Optional[torch.Tensor],
        out_xq: torch.Tensor,
        out_sx: torch.Tensor,
        M: int,
        N: int,
        K: int,
    ) -> bool:
        """S1-D: projection + [residual +=] RMSNorm + 1x32 MXFP8 [+ BF16] of the normalized row (internal entry, not
        a torch op). Returns False without launching anything when select_dense_norm_route_sm120 does not take the
        call (the caller then runs linear_mxfp8_raw and its own norm); otherwise launches the split-K GEMM and
        dense_splitk_reduce_rmsnorm_sm120, updates `residual` in place, writes out_xq / out_sx [/ out_bf16] and
        returns True. Bit-identical to linear_mxfp8_raw followed by keel's rmsnorm_quantize_kernel on the same row."""
        if not select_dense_norm_route_sm120(M, N, K, residual is not None, out_xq is not None and out_sx is not None,
                                             self.ctx):
            return False
        dev = x_fp8.device
        sx_v, sw_int32 = _validate_mxfp8_scales(
            "fish_scales_ops linear_mxfp8_rmsnorm", sx_int32, sw_int32, M, N, K
        )
        sx_int32 = sx_v if sx_v is not None else sx_int32
        x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
        w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        m_pad = (M + 3) & ~3
        tm, tn, _, _, split_k, swizzle_log2, pdl = plan_mxfp8_dense(M, N, K, self.ctx)
        tiles_m = (M + tm - 1) // tm
        tiles_n = N // tn
        grid_x = tiles_m * tiles_n
        sk_kname = _MXFP8_SPLITK_KERNELS[(tm, tn)]
        partials = alloc_workspace(split_k * M * N * 4, dev).view(torch.float32)
        bf16_u16 = out_bf16.view(torch.uint16).view(-1) if out_bf16 is not None else dummy_u16(dev)
        with device_guard(dev):
            get_kernel(sk_kname, 12)(
                x_c.view(torch.uint8).view(M, K),
                w_c.view(torch.uint8).view(N, K),
                raw_flat_i32(sx_int32),
                raw_flat_i32(sw_int32),
                partials,
                M,
                N,
                K,
                m_pad,
                split_k,
                swizzle_log2,
                grid_x,
                pdl,
            )
            get_kernel("dense_splitk_reduce_rmsnorm_sm120", 12)(
                partials,
                residual.view(torch.uint16).view(-1),
                norm_weight.view(torch.uint16).view(-1),
                bf16_u16,
                out_xq.view(torch.uint8).view(-1),
                raw_flat_i32(out_sx),
                M,
                N,
                m_pad,
                split_k,
                1 if is_offset else 0,
                1 if out_bf16 is not None else 0,
                m_pad,
                float(eps),
                pdl,
            )
        return True

    def linear_mxfp8_bf16x_rmsnorm(
        self,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        sw_int32: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        is_offset: int,
        out_bf16: Optional[torch.Tensor],
        out_xq: torch.Tensor,
        out_sx: torch.Tensor,
    ) -> bool:
        """BF16-x form of linear_mxfp8_rmsnorm, following linear_mxfp8_bf16x: the small-M bf16x kernel (no split-K)
        never takes the norm route; otherwise x is quantized (quantize_1x32_packed) and the prequant entry decides."""
        M, K = int(x.shape[0]), int(x.shape[1])
        N = int(w_fp8.shape[0])
        if M == 0 or N == 0 or K == 0:
            return False
        x_vec16 = (x.data_ptr() % 16 == 0)
        if x_vec16 and select_dense_family(M, N, K, bf16x=True, quantized=False, ctx=self.ctx) == "sm120.smallm":
            return False
        if not select_dense_norm_route_sm120(M, N, K, residual is not None, out_xq is not None and out_sx is not None,
                                             self.ctx):
            return False
        x_q, sx = quantize_1x32_packed(x, True)
        w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        return self.linear_mxfp8_rmsnorm(
            x_q, w_c, sx, sw_int32, residual, norm_weight, eps, is_offset, out_bf16, out_xq, out_sx, M, N, K
        )

    def linear_mxfp8_quantized_raw(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sx_int32: torch.Tensor,
        sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor],
        has_bias: int,
        act_code: int,
        M: int,
        N: int,
        K: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = x_fp8.device
        m_pad = (M + 3) & ~3
        kb_out = N >> 7
        if M == 0 or N == 0:
            xq = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=dev)
            sq_km = torch.empty((kb_out, m_pad), dtype=torch.int32, device=dev)
            return xq, sq_km.t()
        if K == 0:
            y_bf16 = _zero_k_dense_bf16(M, N, dev, bias, None, act_code)
            return quantize_1x32_packed(y_bf16, True)
        sx_v, sw_int32 = _validate_mxfp8_scales(
            "fish_scales_ops::linear_mxfp8_quantized_raw", sx_int32, sw_int32, M, N, K
        )
        sx_int32 = sx_v if sx_v is not None else sx_int32
        xq = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=dev)
        sq_km = torch.empty((kb_out, m_pad), dtype=torch.int32, device=dev)

        x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
        w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else dummy_u16(dev)

        tm, tn, _, min_blocks, split_k, swizzle_log2, pdl = plan_mxfp8_dense(M, N, K, self.ctx)

        with device_guard(dev):
            if split_k == 1:
                if tm == 256:
                    tm = 128
                tiles_m = (M + tm - 1) // tm
                tiles_n = N // tn
                if tm == 128 and tn == 128:
                    cfg = get_config()
                    fam_cfg = get_tuning_table(12)["families"]["dense_mxfp8"]
                    bi, force = resolve_force_and_bi(
                        fam_cfg, force_override=parse_force_ksplit(), arch_major=12
                    )
                    dp_tiles, sk_tiles, grid_x = plan_hybrid_sk(
                        tiles_m * tiles_n, K // 128, self.sm_count, bi, cfg.disable_streamk or (force == 1)
                    )
                    if sk_tiles > 0:
                        partials = alloc_workspace(grid_x * 65536, dev).view(torch.float32)
                        flags = streamk_flags_i32(dev, grid_x)
                        sk_p0, sk_p1, sk_p2, sk_p3 = plan_sk_boundary_split(sk_tiles, K // 128, grid_x)
                    else:
                        partials = dummy_f32(dev)
                        flags = dummy_i32(dev)
                        sk_p0 = sk_p1 = sk_p2 = sk_p3 = 0
                    get_kernel("dense_mxfp8_quant_sm120", 12)(
                        x_c.view(torch.uint8).view(M, K),
                        w_c.view(torch.uint8).view(N, K),
                        raw_flat_i32(sx_int32),
                        raw_flat_i32(sw_int32),
                        b_u16,
                        xq.view(torch.uint8).view(-1),
                        sq_km.view(-1),
                        partials,
                        flags,
                        M,
                        N,
                        K,
                        m_pad,
                        has_bias,
                        act_code,
                        swizzle_log2,
                        dp_tiles,
                        sk_tiles,
                        sk_p0,
                        sk_p1,
                        sk_p2,
                        sk_p3,
                        grid_x,
                        pdl,
                    )
                else:
                    grid_x = tiles_m * tiles_n
                    kname = (
                        "dense_mxfp8_quant_32x64_bk128_sm120"
                        if (tm == 32 and tn == 64 and min_blocks == 1)
                        else _MXFP8_DP_QUANT_KERNELS[(tm, tn)]
                    )
                    get_kernel(kname, 12)(
                        x_c.view(torch.uint8).view(M, K),
                        w_c.view(torch.uint8).view(N, K),
                        raw_flat_i32(sx_int32),
                        raw_flat_i32(sw_int32),
                        b_u16,
                        xq.view(torch.uint8).view(-1),
                        sq_km.view(-1),
                        M,
                        N,
                        K,
                        m_pad,
                        has_bias,
                        act_code,
                        swizzle_log2,
                        grid_x,
                        pdl,
                    )
            else:
                tiles_m = (M + tm - 1) // tm
                tiles_n = N // tn
                grid_x = tiles_m * tiles_n
                sk_kname = _MXFP8_SPLITK_KERNELS[(tm, tn)]
                partials = alloc_workspace(split_k * M * N * 4, dev).view(torch.float32)
                red_kname = "dense_splitk_reduce_quant_sm120"
                get_kernel(sk_kname, 12)(
                    x_c.view(torch.uint8).view(M, K),
                    w_c.view(torch.uint8).view(N, K),
                    raw_flat_i32(sx_int32),
                    raw_flat_i32(sw_int32),
                    partials,
                    M,
                    N,
                    K,
                    m_pad,
                    split_k,
                    swizzle_log2,
                    grid_x,
                    pdl,
                )
                total_chunks = m_pad * (N >> 3)
                red_ctas = min(max(1, (total_chunks + 255) // 256), self.sm_count * 16)
                get_kernel(red_kname, 12)(
                    partials,
                    b_u16,
                    xq.view(torch.uint8).view(-1),
                    sq_km.view(-1),
                    M,
                    N,
                    m_pad,
                    split_k,
                    has_bias,
                    act_code,
                    red_ctas,
                    pdl,
                )
        return xq, sq_km.t()

    def linear_fp8(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        sx: torch.Tensor,
        sw: torch.Tensor,
        bias: Optional[torch.Tensor],
        residual: Optional[torch.Tensor],
        has_bias: int,
        has_res: int,
        act_code: int,
        M: int,
        N: int,
        K: int,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_fp8"
        dev = x_fp8.device
        if w_fp8.device != dev or sx.device != dev or sw.device != dev:
            raise RuntimeError(f"{op}: all tensors must be on {dev}")

        if has_bias or has_res or act_code != 0:
            raise NotImplementedError(
                f"{op} (sm_120/sm_121, the block-FP8 1x128 dense kernel): the dense epilogue is not "
                "implemented on the sm_120 block-FP8 route; call without bias/residual/activation and "
                "apply it to the bf16 result"
            )

        sx_packed_in = sx.dtype == torch.int32
        sw_packed_in = sw.dtype == torch.int32
        if sx_packed_in != sw_packed_in:
            raise RuntimeError(
                "sx and sw must both be FP32 (auto-pack each call) or both be int32 (pre-packed); got mixed dtypes"
            )

        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)

        if not sx_packed_in:
            if sx.dtype != torch.float32 or sw.dtype != torch.float32:
                raise RuntimeError(
                    "sm_120 FP8 scales must be FP32 (use quantize_1x128(use_ue8m0=True)) "
                    "or int32 (pre-packed via repack_fp8_act_scales / repack_fp8_wgt_scales)"
                )
            if sx.dim() != 2 or sw.dim() != 2:
                raise ValueError(f"{op}: FP32 sx and sw must be 2D, got {sx.dim()}D and {sw.dim()}D")
            k_blocks_in = int(sx.shape[1])
            if k_blocks_in != K // 128:
                raise RuntimeError(f"sx.size(1) must be K/128; got {k_blocks_in} for K={K}")
            if int(sw.shape[1]) != k_blocks_in:
                raise RuntimeError(f"sw must have same K/128 as sx; got {int(sw.shape[1])}")
            if K == 0:
                return torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
            if int(sx.shape[0]) < M:
                raise ValueError(f"{op}: sx.size(0) ({int(sx.shape[0])}) < M ({M})")
            n_blocks = (N + 127) // 128
            if int(sw.shape[0]) < n_blocks:
                raise ValueError(f"{op}: sw.size(0) ({int(sw.shape[0])}) < ceil(N/128) ({n_blocks})")
            # check=False avoids host sync so linear_fp8 stays CUDA-Graph capturable.
            sx_use = repack_fp8_act_scales(sx, check=False)
            sw_use = repack_fp8_wgt_scales(sw, check=False)
        else:
            if K == 0:
                return torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
            k_groups = ((K // 128) + 3) // 4
            if sx.dim() != 2 or sw.dim() != 2:
                raise ValueError(f"{op}: packed int32 sx and sw must be 2D")
            if int(sx.shape[0]) < M or int(sx.shape[1]) < k_groups or sx.numel() < int(sx.shape[0]) * k_groups:
                raise ValueError(
                    f"{op}: packed sx shape {list(sx.shape)} too small for (M={M}, k_groups={k_groups})"
                )
            if int(sw.shape[0]) < N or int(sw.shape[1]) < k_groups or sw.numel() < int(sw.shape[0]) * k_groups:
                raise ValueError(
                    f"{op}: packed sw shape {list(sw.shape)} too small for (N={N}, k_groups={k_groups})"
                )
            sx_use = sx.t().contiguous().t() if (not sx.is_contiguous() and not sx.t().is_contiguous()) else sx
            sw_use = sw.t().contiguous().t() if (not sw.is_contiguous() and not sw.t().is_contiguous()) else sw

        return self._launch_bsfp8_gemm(x_fp8, w_fp8, sx_use, sw_use, M, N, K)

    def linear_qx(
        self,
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        sw: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        act: int = 0,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_qx"
        M, N, K, has_bias, has_res, act_code = self._validate_linear_qx_operands(
            op, x_bf16, w_fp8, sw, bias, residual, act
        )
        if has_bias or has_res or act_code != 0:
            raise NotImplementedError(
                f"{op} (sm_120/sm_121, the block-FP8 1x128 dense kernel): the dense epilogue is not "
                "implemented on the sm_120 block-FP8 route; call without bias/residual/activation and "
                "apply it to the bf16 result"
            )

        dev = x_bf16.device
        if w_fp8.device != dev or sw.device != dev:
            raise RuntimeError(f"{op}: all tensors must be on {dev}")
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if K == 0:
            return torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
        n_blocks = (N + 127) // 128
        if sw.dim() != 2 or int(sw.shape[0]) < n_blocks or int(sw.shape[1]) != K // 128:
            raise ValueError(
                f"{op}: sw must have shape [>= {n_blocks}, {K // 128}], got {list(sw.shape)}"
            )

        # 4-byte aligned x_bf16 (e.g. offset 4 or 12 when K % 512 == 0) is accepted by linear_qx;
        # clone once into 16B-aligned storage before quantize_1x128_packed (LDG.64).
        x_use = x_bf16 if (x_bf16.data_ptr() % 8 == 0) else x_bf16.clone()
        x_q, sx_p = quantize_1x128_packed(x_use, True)
        sw_p = repack_fp8_wgt_scales(sw, check=False)
        return self._launch_bsfp8_gemm(x_q, w_fp8, sx_p, sw_p, M, N, K)

    def linear_bf16(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        M: int,
        N: int,
        K: int,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_bf16"
        require_bf16_vector_aligned(x, M, K, 4, op, "x")
        dev = x.device
        if w.device != dev:
            raise RuntimeError(f"{op}: x and w must be on {dev}")
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if K == 0:
            return torch.zeros((M, N), dtype=torch.bfloat16, device=dev)

        y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        fam_cfg = get_tuning_table(12)["families"]["dense_bsfp8"]
        swizzle_log2 = max(0, int(fam_cfg.get("raster_swizzle_log2", 0)))
        pdl = dense_pdl_flag(fam_cfg)
        aligned16 = 1 if (x.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0 and K % 32 == 0) else 0
        tiles_m = (M + 63) // 64
        tiles_n = (N + 127) // 128
        grid_x = tiles_m * tiles_n

        with device_guard(dev):
            get_kernel("dense_bf16_sm120", 12)(
                x.view(torch.uint16).view(-1),
                w.view(torch.uint16).view(-1),
                y.view(torch.uint16).view(-1),
                M,
                N,
                K,
                aligned16,
                swizzle_log2,
                grid_x,
                pdl,
            )
        return y


def select_dense_swiglu_route(sm_count: int, M: int, I: int, K: int, tuned: dict) -> tuple[bool, int, int]:
    """S2 route of the fused dense SwiGLU gate/up kernel: sm_90 only (_ops/dense/sm90.py); never taken on this arch."""
    del sm_count, M, I, K, tuned
    return False, 0, 0
