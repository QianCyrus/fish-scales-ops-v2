"""SM120 dense kernel tables, scale validators, and hybrid Stream-K hull math."""
from __future__ import annotations
import functools
import math
from typing import Optional
import torch
from ..._core.device_ctx import device_guard
from .base import raw_flat_i32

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
