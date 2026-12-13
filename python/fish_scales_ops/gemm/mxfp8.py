"""1x32 MXFP8 ops (dense, quantize, grouped MoE, routing, combine) for sm_120/sm_121."""
from __future__ import annotations

import dataclasses
import functools

import torch

from .._core.config import get_config
from .._core.device_ctx import current_device_ctx, get_device_ctx
from .._core.loader import get_tuning_table
from .._core.routing import resolve_force_and_bi
from .._core.workspace import caching_allocator_upper_bound
from . import _epilogue
from .._ops.moe.prewait import routing_prewait_ok


def _tensor_sm_major(t=None) -> int:
    if isinstance(t, torch.Tensor) and t.is_cuda:
        return get_device_ctx(t.device).sm_major
    return current_device_ctx().sm_major


def _sm_count(device=None) -> int:
    return max(1, current_device_ctx(device).sm_count)


def _require_mxfp8_arch(t=None) -> int:
    major = _tensor_sm_major(t)
    if major not in (10, 12):
        raise NotImplementedError(
            "linear_mxfp8 / quantize_1x32_fp8 need sm_100/sm_103 (B200/B300) "
            "or sm_120/121 (RTX 5090 / RTX PRO 6000). On sm_90 (Hopper) use "
            "linear_fp8 + quantize_1x128_fp8 / quantize_128x128_fp8."
        )
    return major


_require_sm120 = _require_mxfp8_arch


def _require_prequant_aligned(op: str, name: str, t: torch.Tensor) -> None:
    if t.numel() > 0 and t.data_ptr() % 16 != 0:
        raise ValueError(
            f"{op}: {name}'s data pointer is {t.data_ptr() % 16} bytes past a 16-byte boundary; the pre-quantized "
            f"activation and its scale must be 16-byte aligned on every route. Pass a tensor of its own (e.g. "
            f".clone()), or a view that starts at a multiple of 16 bytes"
        )


def _require_weight_aligned(op: str, name: str, t: torch.Tensor) -> None:
    if t.numel() > 0 and t.data_ptr() % 16 != 0:
        raise ValueError(
            f"{op}: {name}'s data pointer is {t.data_ptr() % 16} bytes past a 16-byte boundary; the weight and its "
            f"scale must be 16-byte aligned on every route (every tensor fso.dense.prepare_weight returns is). Pass a "
            f"tensor of its own (e.g. .clone()), or a view that starts at a multiple of 16 bytes"
        )


@functools.lru_cache(maxsize=32)
def _is_sm120_device(index: int) -> bool:
    """Only cache immutable capability by CUDA ordinal, never a tensor or a stream."""
    return get_device_ctx(index).sm_major == 12


def linear_mxfp8(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """MXFP8 GEMM y = x_fp8 @ w_fp8^T with packed UE8M0 scales (sx, sw) and an optional fused epilogue.

    Precondition (sm_100 / sm_103 and sm_120 / sm_121 PDL weight prefetch): the GEMM may start reading ``w_fp8`` /
    ``sw`` before ``griddepcontrol.wait`` while the previous kernel on the stream is still finishing (TMA weight
    prefetch on sm_100 / sm_103; small-M weight prefetch on sm_120 / sm_121). Weights must already be in place
    before the call (prepared at load time via ``fso.dense.prepare_weight``, ``quantize_1x32_fp8`` once, etc.); do
    not quantize or write weights and immediately call this GEMM on the same stream with nothing in between: its
    weight reads could overlap the producer's last writes. Any copy the op makes itself (non-contiguous ``w_fp8``,
    non-canonical or 1-D strided ``sw``) is handled automatically by disabling pre-wait PDL weight prefetch
    (``weights_ready=False`` on sm_100 / sm_103; no PDL on sm_120 / sm_121).
    """
    # A contiguous plain call can keep the physical inputs intact. Leave
    # alignment failures and other architectures to the detailed checks below.
    if (
        bias is None and residual is None and activation is None
        and x_fp8.is_cuda and _is_sm120_device(x_fp8.get_device()) and x_fp8.is_contiguous()
        and x_fp8.numel() and not ((x_fp8.data_ptr() | w_fp8.data_ptr() | sx.data_ptr() | sw.data_ptr()) & 15)
    ):
        return torch.ops.fish_scales_ops.linear_mxfp8_raw(x_fp8, w_fp8, sx, sw)
    major = _require_mxfp8_arch(x_fp8)
    _require_prequant_aligned("linear_mxfp8", "x_fp8", x_fp8)
    _require_prequant_aligned("linear_mxfp8", "sx", sx)
    if x_fp8.numel() > 0:
        _require_weight_aligned("linear_mxfp8", "w_fp8", w_fp8)
        _require_weight_aligned("linear_mxfp8", "sw", sw)
    x_fp8 = x_fp8.contiguous()
    epilogue = None
    if bias is not None or residual is not None or activation is not None:
        epilogue = _epilogue.make(
            "linear_mxfp8",
            m=int(x_fp8.shape[0]) if x_fp8.dim() == 2 else -1,
            n=int(w_fp8.shape[0]),
            device=w_fp8.device,
            bias=bias,
            residual=residual,
            activation=activation,
        )
        if major == 10:
            _epilogue.require("sm100.mxfp8", epilogue, "linear_mxfp8")
        else:
            r = torch.ops.fish_scales_ops.sm120_smallm_rules(
                int(x_fp8.shape[0]), int(w_fp8.shape[0]), int(w_fp8.shape[1]), _sm_count(w_fp8.device)
            )
            _epilogue.require("sm120.smallm" if r[0] else "sm120.mxfp8", epilogue, "linear_mxfp8")
    # W is passed as is: the sm100 / sm120 backends make the contiguous copy themselves when needed, and that is
    # what tells them to disable pre-wait PDL weight prefetch (weights_ready=False on sm100; no PDL on sm120 small-M,
    # where kernels read W / SW before griddepcontrol.wait). Copying here would hide the copy kernel from the backend.
    return torch.ops.fish_scales_ops.linear_mxfp8_raw(
        x_fp8.contiguous(),
        w_fp8,
        sx.contiguous() if sx.is_contiguous() else sx,
        sw.contiguous() if sw.is_contiguous() else sw,
        *(() if epilogue is None else _epilogue.raw_args(epilogue)),
    )


def quantize_1x32_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _require_mxfp8_arch(x)
    return torch.ops.fish_scales_ops.quantize_1x32_packed(x.contiguous(), True)


def silu_chunk_mul_quantize_1x32_fp8(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _require_mxfp8_arch(gu)
    return torch.ops.fish_scales_ops.silu_chunk_mul_quantize_1x32(gu.contiguous(), True)


def _require_grouped_arch(t=None) -> int:
    major = _tensor_sm_major(t)
    if major not in (10, 12):
        raise NotImplementedError(
            "the grouped MXFP8 (MoE) path needs sm_100/sm_103 (B200/B300) or "
            "sm_120/121 (RTX 5090 / RTX PRO 6000). On sm_90 (Hopper) use the "
            "block-FP8 grouped surface (linear_fp8_grouped_masked / "
            "moe_layer_fp8_sm90) — Hopper has no MXFP8 hardware."
        )
    return major


_require_sm120_grouped = _require_grouped_arch


def linear_mxfp8_grouped_masked(
    a_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    max_active_groups: int = 0,
    slot_to_expert: torch.Tensor | None = None,
    problem_shapes: torch.Tensor | None = None,
) -> torch.Tensor:
    _require_grouped_arch(a_fp8)
    return torch.ops.fish_scales_ops.linear_mxfp8_grouped_masked(
        a_fp8, w_fp8, sa, sw, masked_m, expected_m, max_active_groups, slot_to_expert, problem_shapes
    )


def linear_mxfp8_grouped_masked_swiglu(
    a_fp8: torch.Tensor,
    w13_fp8: torch.Tensor,
    sa: torch.Tensor,
    sw13: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    max_active_groups: int = 0,
    slot_to_expert: torch.Tensor | None = None,
    problem_shapes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    major = _tensor_sm_major(a_fp8)
    if major not in (10, 12):
        raise NotImplementedError(
            f"linear_mxfp8_grouped_masked_swiglu needs sm_100/sm_103 (B200 / B300) or sm_120/121; this device "
            f"is sm_{major}0, which has no MXFP8 hardware. On sm_90 use the block-FP8 grouped surface."
        )
    return torch.ops.fish_scales_ops.linear_mxfp8_grouped_masked_swiglu(
        a_fp8, w13_fp8, sa, sw13, masked_m, expected_m, max_active_groups, slot_to_expert, problem_shapes
    )


def mxfp8_grouped_swiglu_fused_route(
    m_cap: int,
    n_w: int,
    k: int,
    num_groups: int,
    max_active_groups: int = 0,
    compact: bool = False,
    expected_m: int = 0,
) -> bool:
    return bool(
        torch.ops.fish_scales_ops.mxfp8_grouped_swiglu_fused_route(
            m_cap, n_w, k, num_groups, max_active_groups, compact, int(expected_m)
        )
    )


def mxfp8_grouped_swiglu_available(n_w: int, k: int) -> bool:
    return bool(torch.ops.fish_scales_ops.mxfp8_grouped_swiglu_available(n_w, k))


def mxfp8_grouped_slot_possible(
    m_cap: int,
    n_w: int,
    k: int,
    num_groups: int,
    max_active_groups: int = 0,
    fused_swiglu: bool = False,
    compact: bool = False,
    expected_m: int = 0,
) -> bool:
    return bool(
        torch.ops.fish_scales_ops.mxfp8_grouped_slot_possible(
            m_cap, n_w, k, num_groups, max_active_groups, fused_swiglu, compact, int(expected_m)
        )
    )


def mxfp8_grouped_problem_shapes_consumed(
    m_cap: int,
    n_w: int,
    k: int,
    num_groups: int,
    max_active_groups: int = 0,
    fused_swiglu: bool = False,
    compact: bool = False,
    expected_m: int = 0,
) -> bool:
    return bool(
        torch.ops.fish_scales_ops.mxfp8_grouped_problem_shapes_consumed(
            m_cap, n_w, k, num_groups, max_active_groups, fused_swiglu, compact, int(expected_m)
        )
    )


def _w13_interleave_perm(two_inter: int, device: torch.device) -> torch.Tensor:
    inter = two_inter // 2
    perm = torch.empty(two_inter, dtype=torch.long, device=device)
    idx = torch.arange(inter, dtype=torch.long, device=device)
    perm[0::2] = idx
    perm[1::2] = inter + idx
    return perm


def _sm100_atom_word_index(rows: torch.Tensor, num_kp: int) -> torch.Tensor:
    r = rows % 128
    base = (rows // 128) * (num_kp * 128) + (r % 32) * 4 + (r // 32)
    kp = torch.arange(num_kp, dtype=torch.long, device=rows.device)
    return base[:, None] + kp[None, :] * 128


def interleave_w13_fp8(
    w13_fp8: torch.Tensor,
    sw13: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    major = _tensor_sm_major(w13_fp8)
    if major not in (10, 12):
        raise NotImplementedError(
            f"interleave_w13_fp8 targets the fused FC1 weight layout of sm_100/sm_103 and sm_120/121; "
            f"this device is sm_{major}0, which has no fused FC1 and no use for the interleaved order."
        )
    if w13_fp8.dim() != 3:
        raise ValueError("w13_fp8 must be [G, 2*I, K]")
    g, two_inter, k = w13_fp8.shape
    if two_inter % 2 != 0 or (two_inter // 2) % 128 != 0:
        raise ValueError("w13_fp8.size(1) must be 2*I with I a multiple of 128")
    if k % 128 != 0:
        raise ValueError("K must be a multiple of 128")
    num_kp = k // 128
    if sw13.numel() != g * two_inter * num_kp:
        raise ValueError("sw13 must hold G * 2*I * K/128 int32 words")

    perm = _w13_interleave_perm(two_inter, w13_fp8.device)
    w_out = w13_fp8.index_select(1, perm).contiguous()

    if major == 12:
        s_out = sw13.reshape(g, num_kp, two_inter).index_select(2, perm.to(sw13.device)).contiguous()
        return w_out, s_out.reshape(sw13.shape)

    dst = _sm100_atom_word_index(torch.arange(two_inter, dtype=torch.long, device=sw13.device), num_kp).reshape(-1)
    src = _sm100_atom_word_index(perm.to(sw13.device), num_kp).reshape(-1)
    s_flat = sw13.reshape(g, -1)
    s_out = torch.empty_like(s_flat)
    s_out[:, dst] = s_flat[:, src]
    return w_out, s_out.reshape(sw13.shape)


def _ue8m0_scale_handle(sf: torch.Tensor, row_perm: torch.Tensor | None = None) -> torch.Tensor:
    major = _require_grouped_arch(sf)
    if sf.dtype != torch.uint8 or sf.dim() != 3 or int(sf.shape[2]) % 4 != 0:
        raise ValueError(
            f"_ue8m0_scale_handle: sf must be uint8 [G, N, K/32] with K % 128 == 0, got {sf.dtype} {list(sf.shape)}"
        )
    g, n, kb = int(sf.shape[0]), int(sf.shape[1]), int(sf.shape[2]) // 4
    s = sf.contiguous()
    if s.storage_offset() % 4 != 0:
        s = s.clone()
    words = s.view(torch.int32)
    if row_perm is not None:
        words = words.index_select(1, row_perm.to(device=words.device, dtype=torch.long))
    if major == 12:
        return words.transpose(1, 2).contiguous()
    n_pad = (n + 127) // 128 * 128
    out = torch.zeros(g, n_pad * kb, dtype=torch.int32, device=sf.device)
    dst = _sm100_atom_word_index(torch.arange(n, dtype=torch.long, device=sf.device), kb).reshape(-1)
    out[:, dst] = words.reshape(g, n * kb)
    return out


def _quantize_mxfp4_1x32(w: torch.Tensor, budget_bytes: int = 256 * 1024 * 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """RTN OCP MXFP4 (E2M1 round-to-nearest-even + 1x32 UE8M0 RCEIL) packing for 2-D [N, K] weights.

    Returns (w_packed_u8 [N, K//2], sf_u8 [N, K//32]) with low nibble = col 2j, high nibble = col 2j+1
    (compressed-tensors mxfp4-pack-quantized layout) and UE8M0 bytes strictly in [0, 254].

    Rejects NaN with ValueError (OCP E2M1 has no NaN encoding and UE8M0 scale byte 255 is disallowed);
    ±Inf saturates cleanly to ±6.0 * 2^127 (b = 254, nibbles 0x7 / 0xF), matching satfinite semantics.
    """
    if w.dim() != 2 or int(w.shape[1]) % 32 != 0:
        raise ValueError(f"_quantize_mxfp4_1x32: w must be 2-D [N, K] with K % 32 == 0, got {tuple(w.shape)}")
    n, k = int(w.shape[0]), int(w.shape[1])
    dev = w.device
    if n > 0 and k > 0 and bool(torch.isnan(w).any().item()):
        raise ValueError(
            "_quantize_mxfp4_1x32: weight contains NaN; OCP MXFP4 (E2M1) has no NaN encoding "
            "and UE8M0 scale byte 255 is disallowed"
        )
    w_out = torch.empty((n, k // 2), dtype=torch.uint8, device=dev)
    s_out = torch.empty((n, k // 32), dtype=torch.uint8, device=dev)
    if n == 0 or k == 0:
        return w_out, s_out
    rows = max(1, budget_bytes // max(1, k * 16))
    for r0 in range(0, n, rows):
        r1 = min(r0 + rows, n)
        blk = w[r0:r1].to(torch.float32).reshape(r1 - r0, k // 32, 32)
        amax = blk.abs().amax(dim=-1)
        # RCEIL UE8M0: smallest power-of-two scale s = 2^(b-127) with amax / s <= 6.0 (zero clipping, b in [0, 254]).
        raw = amax / 6.0
        exp = torch.where(
            torch.isfinite(raw) & (raw > 0.0),
            torch.ceil(torch.log2(raw.clamp(min=2.0**-127))),
            torch.where(torch.isinf(raw), torch.full_like(raw, 127.0), torch.full_like(raw, -127.0)),
        )
        b = (exp.clamp(-127.0, 127.0).to(torch.int32) + 127).to(torch.uint8)
        inv_s = torch.where(amax > 0.0, torch.pow(2.0, (127 - b.to(torch.int32)).to(torch.float32)), torch.zeros_like(amax))
        v = blk * inv_s.unsqueeze(-1)
        sign = torch.signbit(blk).to(torch.uint8) << 3
        av = v.abs()
        # Exact OCP E2M1 ties-to-even (even codes {0,2,4,6} keep exact midpoints; odd codes {1,3,5,7} open).
        code = torch.zeros_like(sign)
        code = torch.where(av > 0.25, torch.ones_like(code), code)
        code = torch.where(av >= 0.75, torch.full_like(code, 2), code)
        code = torch.where(av > 1.25, torch.full_like(code, 3), code)
        code = torch.where(av >= 1.75, torch.full_like(code, 4), code)
        code = torch.where(av > 2.5, torch.full_like(code, 5), code)
        code = torch.where(av >= 3.5, torch.full_like(code, 6), code)
        code = torch.where(av > 5.0, torch.full_like(code, 7), code)
        nib = (code | sign).reshape(r1 - r0, k)
        w_out[r0:r1] = nib[:, 0::2] | (nib[:, 1::2] << 4)
        s_out[r0:r1] = b
    return w_out, s_out


def quantize_1x32_grouped_gather_fp8(
    x: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk: int,
    num_groups: int,
    m_cap: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _require_grouped_arch(x)
    return torch.ops.fish_scales_ops.quantize_1x32_grouped_gather(
        x.contiguous(), slot_of_flat, topk, num_groups, m_cap, True
    )


def silu_chunk_mul_quantize_1x32_grouped_fp8(
    gu: torch.Tensor,
    slot_of_flat: torch.Tensor,
    pairwise: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    major = _require_grouped_arch(gu)
    if pairwise and major not in (10, 12):
        raise NotImplementedError(
            f"silu_chunk_mul_quantize_1x32_grouped_fp8(pairwise=True) targets the interleaved gate_up "
            f"layout of the architectures that have a fused FC1 (sm_100/sm_103 and sm_120/121); this "
            f"device is sm_{major}0."
        )
    return torch.ops.fish_scales_ops.silu_chunk_mul_quantize_1x32_grouped(gu, slot_of_flat, True, pairwise)


def _fused_combine_engages(m: int, topk: int, hidden: int, arch_major: int | None) -> bool:
    maj = arch_major if arch_major in (9, 10, 12) else None
    slab_bytes = int(get_tuning_table(maj)["host_family_select"]["fused_combine_slab_bytes"])
    return m * topk * hidden * 2 >= slab_bytes


def moe_layer_fused_combine_engages_sm120(m: int, topk: int, hidden: int) -> bool:
    return _fused_combine_engages(m, topk, hidden, current_device_ctx().sm_major)


def linear_mxfp8_grouped_masked_combine(
    a_fp8: torch.Tensor,
    w2_fp8: torch.Tensor,
    sa: torch.Tensor,
    sw2: torch.Tensor,
    masked_m: torch.Tensor,
    row_map: torch.Tensor,
    weight_of_slot: torch.Tensor,
    out: torch.Tensor,
    expected_m: int,
    max_active_groups: int = 0,
) -> torch.Tensor:
    major = _require_grouped_arch(a_fp8)
    if major != 12:
        raise NotImplementedError(
            f"linear_mxfp8_grouped_masked_combine is the sm_120/121 fused-combine FC2; this device is sm_{major}0."
        )
    return torch.ops.fish_scales_ops.linear_mxfp8_grouped_masked_combine(
        a_fp8, w2_fp8, sa, sw2, masked_m, row_map, weight_of_slot, out, int(expected_m), int(max_active_groups)
    )


def quantize_1x32_grouped_gather_out_fp8(
    x: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk: int,
    num_groups: int,
    m_cap: int,
    x_q: torch.Tensor,
    packed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _require_grouped_arch(x)
    torch.ops.fish_scales_ops.quantize_1x32_grouped_gather_out(
        x.contiguous(), slot_of_flat, int(topk), int(num_groups), int(m_cap), True, x_q, packed
    )
    return x_q, packed


def silu_chunk_mul_quantize_1x32_grouped_out_fp8(
    gu: torch.Tensor,
    slot_of_flat: torch.Tensor,
    dq: torch.Tensor,
    sd: torch.Tensor,
    pairwise: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    major = _require_grouped_arch(gu)
    if pairwise and major not in (10, 12):
        raise NotImplementedError(
            f"silu_chunk_mul_quantize_1x32_grouped_out_fp8(pairwise=True) targets the interleaved gate_up "
            f"layout of the architectures that have a fused FC1 (sm_100/sm_103 and sm_120/121); this "
            f"device is sm_{major}0."
        )
    torch.ops.fish_scales_ops.silu_chunk_mul_quantize_1x32_grouped_out(gu, slot_of_flat, True, pairwise, dq, sd)
    return dq, sd


def linear_mxfp8_grouped_compact(
    a_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor,
    m_cap: int,
    expected_m: int,
    max_active_groups: int,
    slot_to_expert: torch.Tensor | None = None,
    problem_shapes: torch.Tensor | None = None,
    ptr_arrays: torch.Tensor | None = None,
    *,
    d: torch.Tensor,
    slot_sched: torch.Tensor | None = None,
    slot_tiles: torch.Tensor | None = None,
) -> torch.Tensor:
    _require_grouped_arch(a_fp8)
    torch.ops.fish_scales_ops.linear_mxfp8_grouped_compact(
        a_fp8, w_fp8, sa, sw, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups),
        slot_to_expert, problem_shapes, ptr_arrays, d, slot_sched, slot_tiles,
    )
    return d


def linear_mxfp8_grouped_compact_swiglu(
    a_fp8: torch.Tensor,
    w13_fp8: torch.Tensor,
    sa: torch.Tensor,
    sw13: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor,
    m_cap: int,
    expected_m: int,
    max_active_groups: int,
    slot_to_expert: torch.Tensor | None = None,
    problem_shapes: torch.Tensor | None = None,
    ptr_arrays: torch.Tensor | None = None,
    *,
    dq: torch.Tensor,
    sd: torch.Tensor,
    slot_sched: torch.Tensor | None = None,
    slot_tiles: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    _require_grouped_arch(a_fp8)
    torch.ops.fish_scales_ops.linear_mxfp8_grouped_compact_swiglu(
        a_fp8, w13_fp8, sa, sw13, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups),
        slot_to_expert, problem_shapes, ptr_arrays, dq, sd, slot_sched, slot_tiles,
    )
    return dq, sd


def linear_mxfp8_grouped_compact_combine(
    a_fp8: torch.Tensor,
    w2_fp8: torch.Tensor,
    sa: torch.Tensor,
    sw2: torch.Tensor,
    masked_m: torch.Tensor,
    blk0: torch.Tensor,
    row_map: torch.Tensor,
    weight_of_slot: torch.Tensor,
    m_cap: int,
    expected_m: int,
    max_active_groups: int,
    out: torch.Tensor,
) -> torch.Tensor:
    major = _require_grouped_arch(a_fp8)
    if major != 12:
        raise NotImplementedError(
            f"linear_mxfp8_grouped_compact_combine is the sm_120/121 fused-combine FC2; this device is sm_{major}0."
        )
    torch.ops.fish_scales_ops.linear_mxfp8_grouped_compact_combine(
        a_fp8, w2_fp8, sa, sw2, masked_m, blk0, row_map, weight_of_slot, int(m_cap), int(expected_m),
        int(max_active_groups), out,
    )
    return out


def moe_build_routing(
    topk_ids: torch.Tensor,
    num_groups: int,
    m_cap: int,
    *,
    with_slots: bool = False,
    problem_shapes_for: list[tuple[int, int]] | None = None,
    topk_w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    nk: list[int] = []
    if problem_shapes_for:
        for pair in problem_shapes_for:
            n, k = pair
            nk.extend((int(n), int(k)))
    masked_m, row_map, slot_of_flat, slot_to_expert, problem_shapes, weight_of_slot = (
        torch.ops.fish_scales_ops.moe_build_routing(topk_ids, num_groups, m_cap, with_slots, nk, topk_w)
    )
    out: tuple[torch.Tensor, ...] = (masked_m, row_map, slot_of_flat)
    if with_slots:
        out = out + (slot_to_expert,)
    if nk:
        out = out + ([problem_shapes[i] for i in range(problem_shapes.shape[0])],)
    if topk_w is not None:
        out = out + (weight_of_slot,)
    return out


def moe_compact_num_blocks(tokens: int, topk: int, num_groups: int) -> int:
    pairs = int(tokens) * int(topk)
    return max(1, (pairs + 127 * min(int(num_groups), pairs)) // 128)


def moe_build_routing_compact(
    topk_ids: torch.Tensor,
    num_groups: int,
    num_blocks: int | None = None,
    *,
    with_slots: bool = False,
    with_row_map: bool = False,
    topk_w: torch.Tensor | None = None,
    problem_shapes_for: list[tuple[int, int]] | None = None,
    ptr_bases: list | None = None,
    ptr_strides: list | None = None,
    with_tiles: bool = False,
) -> tuple[torch.Tensor, ...]:
    m, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    if num_blocks is None:
        num_blocks = moe_compact_num_blocks(m, topk, num_groups)
    nk: list[int] = []
    for pair in problem_shapes_for or ():
        n, k = pair
        nk.extend((int(n), int(k)))

    def _flat(items):
        out = []
        for x in items or ():
            if isinstance(x, (list, tuple)):
                out.extend(x)
            else:
                out.append(x)
        return out

    bases = _flat(ptr_bases)
    strides = [int(s) for s in _flat(ptr_strides)]
    return tuple(
        torch.ops.fish_scales_ops.moe_build_routing_compact(
            topk_ids, int(num_groups), int(num_blocks), bool(with_slots), bool(with_row_map), topk_w, nk,
            bases if bases else None, strides, bool(with_tiles),
        )
    )


def moe_topk_from_logits(
    logits: torch.Tensor,
    topk: int,
    *,
    renormalize: bool = True,
    with_shared_gate: bool = False,
    num_token_non_padded: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.fish_scales_ops.moe_topk_from_logits(
        logits, int(topk), bool(renormalize), bool(with_shared_gate), num_token_non_padded, expert_map,
    )


def moe_router_topk(
    hidden: torch.Tensor,
    router_weight: torch.Tensor,
    topk: int,
    *,
    renormalize: bool = True,
    with_shared_gate: bool = False,
    num_token_non_padded: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = torch.nn.functional.linear(hidden, router_weight)
    return moe_topk_from_logits(
        logits, topk, renormalize=renormalize, with_shared_gate=with_shared_gate,
        num_token_non_padded=num_token_non_padded, expert_map=expert_map,
    )


def moe_build_sorted(
    topk_ids: torch.Tensor,
    num_groups: int,
    block_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.fish_scales_ops.moe_build_sorted(topk_ids, num_groups, block_m)


def moe_combine(
    dn: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops.fish_scales_ops.moe_combine(dn, slot_of_flat, topk_w, bias, bias_scale, out)


def moe_combine_sorted(
    dn: torch.Tensor,
    flat_to_sorted: torch.Tensor,
    topk_w: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.fish_scales_ops.moe_combine_sorted(dn, flat_to_sorted, topk_w)


def quantize_moe_weights_1x32_fp8(
    w: torch.Tensor,
    w13_interleave: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    major = _require_grouped_arch(w)
    if w.dim() != 3:
        raise ValueError("w must be [G, N, K]")
    G, N, K = w.shape
    if N % 128 != 0 or K % 128 != 0:
        raise ValueError("N and K must be multiples of 128")
    if w13_interleave:
        if major not in (10, 12):
            raise NotImplementedError(
                f"quantize_moe_weights_1x32_fp8(w13_interleave=True) targets the fused FC1 of sm_100/sm_103 and "
                f"sm_120/121; this device is sm_{major}0, which has no fused FC1."
            )
        if (N // 2) % 128 != 0:
            raise ValueError("w13_interleave needs N = 2*I with I a multiple of 128")
        w = w.index_select(1, _w13_interleave_perm(N, w.device))
    kp = K // 128
    w_fp8 = torch.empty(G, N, K, device=w.device, dtype=torch.float8_e4m3fn)
    if major == 10:
        sw = torch.empty(G, N * kp, device=w.device, dtype=torch.int32)
        for g in range(G):
            q, s = torch.ops.fish_scales_ops.quantize_1x32_packed(w[g].contiguous(), True)
            w_fp8[g].copy_(q)
            sw[g].copy_(s)
    else:
        sw = torch.empty(G, kp, N, device=w.device, dtype=torch.int32)
        for g in range(G):
            q, s = torch.ops.fish_scales_ops.quantize_1x32_packed(w[g].contiguous(), True)
            w_fp8[g].copy_(q)
            sw[g].copy_(s.t().view(kp, N))
    return w_fp8, sw


# Register the single INTERNAL_FAKED op (verbatim 0.3.0 contract; never in CALLER_FAKED)
@torch.library.register_fake("fish_scales_ops::linear_mxfp8_grouped_compact_fc1_fc2")
def _linear_mxfp8_grouped_compact_fc1_fc2_fake(
    a, w13, sa, sw13, w2, sw2, masked_m, blk0, m_cap, expected_m,
    max_active_groups, slot_to_expert, slot_sched, dq, sd, dn, slot_tiles=None,
):
    return None


@dataclasses.dataclass(frozen=True)
class _Mxfp8LayerPlan:
    m_cap: int
    expected_m: int
    max_active_groups: int
    fused_fc1: bool
    want_slots: bool
    want_ps_fc1: bool
    want_ps_fc2: bool
    scatter: bool
    compact: bool = False
    num_blocks: int = 0
    rows: int = 0
    want_tiles: bool = False
    fused_slot: bool = False


_REGION_ALIGN = 1024


def _align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


@dataclasses.dataclass(frozen=True)
class _CompactRegion:
    sh_off: int
    gu_off: int
    total: int


def _compact_region(plan: _Mxfp8LayerPlan, hidden: int, n_w: int) -> _CompactRegion:
    r = plan.rows
    sh_off = _align_up(r * hidden, _REGION_ALIGN)
    end = sh_off + 4 * r * (hidden // 128)
    gu_off = -1
    if not plan.fused_fc1:
        gu_off = _align_up(end, _REGION_ALIGN)
        end = gu_off + 2 * r * n_w
    dn_bytes = 0 if (plan.scatter or plan.fused_slot) else 2 * r * hidden
    return _CompactRegion(sh_off, gu_off, max(end, dn_bytes))


_SLOT_TOKEN_TILE = 64


def _compact_tiles_cap(pairs: int, num_groups: int) -> int:
    return max(1, (pairs + 63 * min(num_groups, pairs)) // _SLOT_TOKEN_TILE)


def _mxfp8_layer_plan(
    m: int, topk: int, num_experts: int, n_w: int, hidden_size: int, inter: int,
    w13_interleaved: bool, fused_combine: bool,
    arch_major: int | None = None,
    fp4_weights: bool = False,
    unique_experts_per_token: bool = False,
) -> _Mxfp8LayerPlan:
    ops = torch.ops.fish_scales_ops
    major = arch_major if arch_major is not None else current_device_ctx().sm_major
    rows = m * topk
    # On sm_100, external untrusted topk_ids (or many-to-one expert_map) can duplicate expert IDs
    # within a token row (up to M*topk pairs per expert); keep conservative align_up(M*topk, 4).
    # When row-uniqueness is guaranteed (internal top-k router with absent/injective expert_map,
    # or explicit unique_experts_per_token=True), each expert receives <= M rows, keeping M <= 64
    # on the lightweight with_tiles=False (list_mode=0) fast path.
    cfg = get_config()
    compact = cfg.moe_compact
    # SM120 compact routes use act_rows for capacity. Masked routes must also
    # hold all pairs if every slot in a token repeats the same expert.
    if (major == 10 and not unique_experts_per_token) or (major == 12 and fp4_weights and not compact):
        m_cap = (rows + 3) // 4 * 4
    else:
        m_cap = (m + 3) // 4 * 4
    expected_m = max(1, (rows + num_experts - 1) // num_experts)
    slot_exp = (expected_m + 1) if (fp4_weights and expected_m == 64) else expected_m
    max_active_groups = min(rows, num_experts)
    fused_fc1 = bool(w13_interleaved) and bool(
        ops.mxfp8_grouped_swiglu_fused_route(m_cap, n_w, hidden_size, num_experts, max_active_groups, compact, slot_exp)
    )
    want_slots = want_ps_fc1 = want_ps_fc2 = scatter = fused_slot = False
    if major == 10:
        slot_fc1 = bool(
            ops.mxfp8_grouped_slot_possible(
                m_cap, n_w, hidden_size, num_experts, max_active_groups, fused_fc1, compact, slot_exp
            )
        )
        slot_fc2 = bool(
            ops.mxfp8_grouped_slot_possible(
                m_cap, hidden_size, inter, num_experts, max_active_groups, False, compact, slot_exp
            )
        )
        want_slots = slot_fc1 or slot_fc2
        want_ps_fc1 = bool(
            ops.mxfp8_grouped_problem_shapes_consumed(
                m_cap, n_w, hidden_size, num_experts, max_active_groups, fused_fc1, compact, slot_exp
            )
        )
        want_ps_fc2 = bool(
            ops.mxfp8_grouped_problem_shapes_consumed(
                m_cap, hidden_size, inter, num_experts, max_active_groups, False, compact, slot_exp
            )
        )
        fused_slot = bool(
            compact and fused_fc1 and not want_ps_fc1 and not want_ps_fc2
            and cfg.moe_slot_fused and slot_fc1 and slot_fc2
        )
    else:
        maj_tbl = major if major in (9, 10, 12) else None
        bi, _ = resolve_force_and_bi(get_tuning_table(maj_tbl)["families"]["moe_grouped"], arch_major=major)
        scatter = not fp4_weights and (bi == 0) and bool(fused_combine) and _fused_combine_engages(m, topk, hidden_size, major)
    num_blocks = moe_compact_num_blocks(m, topk, num_experts) if compact else 0
    r = 128 * (num_blocks + 1) if compact else 0
    want_tiles = bool(compact and want_slots and m_cap > _SLOT_TOKEN_TILE)
    return _Mxfp8LayerPlan(
        m_cap, expected_m, max_active_groups, fused_fc1, want_slots, want_ps_fc1, want_ps_fc2,
        scatter, compact, num_blocks, r, want_tiles, fused_slot,
    )


def _mxfp8_plan_bytes(
    plan: _Mxfp8LayerPlan, m: int, topk: int, num_experts: int, hidden: int, inter: int,
    arch_major: int | None = None,
) -> int:
    a = caching_allocator_upper_bound
    major = arch_major if arch_major is not None else current_device_ctx().sm_major
    if plan.compact:
        g, r = num_experts, plan.rows
        n_ps = int(plan.want_ps_fc1) + int(plan.want_ps_fc2)
        total = a(4 * g) + a(4 * (g + 1)) + a(4 * m * topk)
        if plan.want_slots:
            total += a(4 * g)
            total += a(4 * (2 + 2 * g + (plan.num_blocks if plan.want_tiles else 0)))
        if plan.want_tiles:
            total += a(4 * (_compact_tiles_cap(m * topk, g) + 1))
        if n_ps:
            total += a(4 * 3 * g * n_ps)
            total += a(8 * 3 * g * n_ps)
        if plan.scatter:
            total += 2 * a(4 * plan.num_blocks * 128)
        total += a(_compact_region(plan, hidden, 2 * inter).total)
        if plan.fused_slot:
            total += a(2 * r * hidden)
        total += a(r * inter) + a(4 * r * (inter // 128))
        total += a(2 * m * hidden)
        return total
    g, mc = num_experts, plan.m_cap
    m_sf = (mc + 127) // 128 * 128 if major == 10 else mc
    total = a(4 * g) + a(4 * g * mc) + a(4 * m * topk)
    if plan.want_slots:
        total += a(4 * g)
    n_ps = int(plan.want_ps_fc1) + int(plan.want_ps_fc2)
    if n_ps:
        total += a(4 * 3 * g * n_ps)
    if plan.scatter:
        total += a(4 * g * mc)
    total += a(g * mc * hidden) + a(4 * g * m_sf * (hidden // 128))
    if not plan.fused_fc1:
        total += a(2 * g * mc * 2 * inter)
    total += a(g * mc * inter) + a(4 * g * m_sf * (inter // 128))
    if not plan.scatter:
        total += a(2 * g * mc * hidden)
    total += a(2 * m * hidden)
    return total


def _moe_layer_transient_bytes_mxfp8(
    tokens: int,
    num_experts: int,
    topk: int,
    hidden: int,
    inter: int,
    *,
    w13_interleaved: bool,
    fused_combine: bool = False,
    fp4_weights: bool = False,
    unique_experts_per_token: bool = False,
) -> int:
    major = _require_grouped_arch()
    for name, v in (("tokens", tokens), ("num_experts", num_experts), ("topk", topk), ("hidden", hidden), ("inter", inter)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise ValueError(f"moe_layer_transient_bytes_mxfp8: {name} must be a non-negative int, got {v!r}")
    if tokens == 0:
        return 0
    if num_experts < 1 or topk < 1 or hidden % 128 or inter % 128:
        raise ValueError(
            "moe_layer_transient_bytes_mxfp8: needs num_experts >= 1, topk >= 1 and hidden and inter "
            f"multiples of 128, got num_experts={num_experts}, topk={topk}, hidden={hidden}, inter={inter}"
        )
    plan = _mxfp8_layer_plan(
        tokens, topk, num_experts, 2 * inter, hidden, inter, w13_interleaved, fused_combine,
        arch_major=major, fp4_weights=fp4_weights, unique_experts_per_token=unique_experts_per_token,
    )
    return _mxfp8_plan_bytes(plan, tokens, topk, num_experts, hidden, inter, arch_major=major)


def moe_layer_transient_bytes_mxfp8(
    tokens: int,
    num_experts: int,
    topk: int,
    hidden: int,
    inter: int,
    *,
    w13_interleaved: bool,
    fused_combine: bool = False,
) -> int:
    return _moe_layer_transient_bytes_mxfp8(
        tokens, num_experts, topk, hidden, inter,
        w13_interleaved=w13_interleaved, fused_combine=fused_combine, fp4_weights=False,
    )


def _moe_layer_mxfp8_compact(
    hidden, w13_fp8, sw13, w2_fp8, sw2, topk_ids, topk_w, plan, *,
    bias, bias_scale, out, join, w13_interleaved,
    num_token_non_padded: torch.Tensor | None = None,
) -> torch.Tensor:
    ops = torch.ops.fish_scales_ops
    m = int(hidden.shape[0])
    num_experts = int(w13_fp8.shape[0])
    topk = int(topk_ids.shape[1])
    n_w = int(w13_fp8.shape[1])
    hsz = int(hidden.shape[1])
    inter = n_w // 2
    r = plan.rows
    dev = hidden.device
    sm100 = _tensor_sm_major(hidden) == 10
    fp8 = torch.float8_e4m3fn

    def scale_shape(k: int) -> tuple[int, ...]:
        return (1, r * (k // 128)) if sm100 else (1, k // 128, r)

    reg = _compact_region(plan, hsz, n_w)
    region = torch.empty(reg.total, device=dev, dtype=torch.uint8)
    hq = region[: r * hsz].view(fp8).view(1, r, hsz)
    sh = region[reg.sh_off : reg.sh_off + 4 * r * (hsz // 128)].view(torch.int32).view(scale_shape(hsz))
    gu = None if plan.fused_fc1 else (
        region[reg.gu_off : reg.gu_off + 2 * r * n_w].view(torch.bfloat16).view(1, r, n_w)
    )
    dq = torch.empty(1, r, inter, device=dev, dtype=fp8)
    sd = torch.empty(scale_shape(inter), device=dev, dtype=torch.int32)
    if plan.fused_slot:
        dn = torch.empty(1, r, hsz, device=dev, dtype=torch.bfloat16)
    else:
        dn = None if plan.scatter else region[: 2 * r * hsz].view(torch.bfloat16).view(1, r, hsz)

    if num_token_non_padded is not None:
        if not sm100:
            raise NotImplementedError("num_token_non_padded requires SM100 compact MoE routing")
        # SM100 compact prefill/slot GEMMs never consume problem_shapes/ptr_arrays, so bypass nk
        # and always honor num_token_non_padded via SM100 build_routing_compact (even when expected_m > 64).
        from .._ops.moe import get_moe_backend
        masked_m, blk0, slot_of_flat, slots, _shapes, _ptrs, row_map, weight_of_slot, slot_sched, slot_tiles = (
            get_moe_backend(dev).build_routing_compact(
                topk_ids, num_experts, plan.num_blocks, plan.want_slots, plan.scatter,
                topk_w if plan.scatter else None, (), None, (), plan.want_tiles,
                num_se=0, n_valid=num_token_non_padded,
            )
        )
        ps_fc1 = ptr_fc1 = ps_fc2 = ptr_fc2 = None
    else:
        nk: list[int] = []
        bases: list[torch.Tensor] = []
        strides: list[int] = []
        if plan.want_ps_fc1:
            nk += [n_w, hsz]
            if plan.fused_fc1:
                bases += [hq, sh, dq]
                strides += [hsz, 4 * hsz, inter]
            else:
                bases += [hq, sh, gu]
                strides += [hsz, 4 * hsz, 2 * n_w]
        if plan.want_ps_fc2:
            nk += [hsz, inter]
            bases += [dq, sd, dn]
            strides += [inter, 4 * inter, 2 * hsz]
        masked_m, blk0, slot_of_flat, slots, shapes, ptrs, row_map, weight_of_slot, slot_sched, slot_tiles = (
            ops.moe_build_routing_compact(
                topk_ids, num_experts, plan.num_blocks, plan.want_slots, plan.scatter,
                topk_w if plan.scatter else None, nk, bases if bases else None, strides, plan.want_tiles,
            )
        )
        ps_fc1 = shapes[0] if plan.want_ps_fc1 else None
        ptr_fc1 = ptrs[0] if plan.want_ps_fc1 else None
        i2 = 1 if plan.want_ps_fc1 else 0
        ps_fc2 = shapes[i2] if plan.want_ps_fc2 else None
        ptr_fc2 = ptrs[i2] if plan.want_ps_fc2 else None
    slot_to_expert = slots if plan.want_slots else None
    sched = slot_sched if plan.want_slots else None
    tiles = slot_tiles if plan.want_tiles else None

    # Launch order (D2', REVERT_NOTES.md): routing -> gather -> grouped FC1 -> [SiLU quant] -> [torch fill] -> grouped
    # FC2. The routing kernel is never a grouped GEMM's direct predecessor and the gather kernel waits for it before
    # releasing anything, so the grouped GEMMs may read masked_m / blk0 before their wait (routing_prewait_ok, sm120).
    # Keep it that way: no kernel that writes masked_m / blk0 may be launched right before a grouped GEMM below.
    ops.quantize_1x32_grouped_gather_out(hidden, slot_of_flat, topk, 1, r, True, hq, sh)
    a1 = hq.view(r, hsz)
    if plan.fused_slot:
        with routing_prewait_ok():
            ops.linear_mxfp8_grouped_compact_fc1_fc2(
                a1, w13_fp8, sh, sw13, w2_fp8, sw2, masked_m, blk0,
                plan.m_cap, plan.expected_m, plan.max_active_groups,
                slot_to_expert, sched, dq.view(r, inter), sd, dn.view(r, hsz), tiles,
            )
        if join is not None:
            join()
        return ops.moe_combine(dn, slot_of_flat, topk_w, bias, bias_scale, out)

    if plan.fused_fc1:
        with routing_prewait_ok():
            ops.linear_mxfp8_grouped_compact_swiglu(
                a1, w13_fp8, sh, sw13, masked_m, blk0, plan.m_cap, plan.expected_m, plan.max_active_groups,
                slot_to_expert, ps_fc1, ptr_fc1, dq.view(r, inter), sd, sched, tiles,
            )
    else:
        with routing_prewait_ok():
            ops.linear_mxfp8_grouped_compact(
                a1, w13_fp8, sh, sw13, masked_m, blk0, plan.m_cap, plan.expected_m, plan.max_active_groups,
                slot_to_expert, ps_fc1, ptr_fc1, gu.view(r, n_w), sched, tiles,
            )
        if w13_fp8.dtype == torch.uint8:
            from .._ops.quant import _silu_grouped_mxfp4
            _silu_grouped_mxfp4(gu, slot_of_flat, w13_interleaved, dq, sd)
        else:
            ops.silu_chunk_mul_quantize_1x32_grouped_out(gu, slot_of_flat, True, w13_interleaved, dq, sd)
    a2 = dq.view(r, inter)
    if plan.scatter:
        dst = out if out is not None else torch.empty(m, hsz, device=dev, dtype=torch.bfloat16)
        if join is not None:
            join()
        if bias is None:
            dst.zero_()
        elif bias_scale is None:
            dst.copy_(bias)
        else:
            torch.mul(bias, bias_scale.unsqueeze(1), out=dst)
        with routing_prewait_ok():
            ops.linear_mxfp8_grouped_compact_combine(
                a2, w2_fp8, sd, sw2, masked_m, blk0, row_map, weight_of_slot, plan.m_cap, plan.expected_m,
                plan.max_active_groups, dst,
            )
        return dst
    with routing_prewait_ok():
        ops.linear_mxfp8_grouped_compact(
            a2, w2_fp8, sd, sw2, masked_m, blk0, plan.m_cap, plan.expected_m, plan.max_active_groups,
            slot_to_expert, ps_fc2, ptr_fc2, dn.view(r, hsz), sched, tiles,
        )
    if join is not None:
        join()
    return ops.moe_combine(dn, slot_of_flat, topk_w, bias, bias_scale, out)


def _moe_layer_mxfp8(
    hidden: torch.Tensor,
    w13_fp8: torch.Tensor,
    sw13: torch.Tensor,
    w2_fp8: torch.Tensor,
    sw2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    join=None,
    w13_interleaved: bool = False,
    fused_combine: bool = False,
    unique_experts_per_token: bool = False,
    num_token_non_padded: torch.Tensor | None = None,
) -> torch.Tensor:
    ops = torch.ops.fish_scales_ops
    m = int(hidden.shape[0])
    if m == 0:
        return out if out is not None else torch.empty_like(hidden)
    num_experts = int(w13_fp8.shape[0])
    topk = int(topk_ids.shape[1])
    n_w = int(w13_fp8.shape[1])
    hidden_size = int(hidden.shape[1])
    inter = n_w // 2
    major = _tensor_sm_major(hidden)
    plan = _mxfp8_layer_plan(
        m, topk, num_experts, n_w, hidden_size, inter, w13_interleaved, fused_combine,
        arch_major=major, fp4_weights=(w13_fp8.dtype == torch.uint8),
        unique_experts_per_token=unique_experts_per_token,
    )
    if num_token_non_padded is not None and not (major == 10 and plan.compact):
        raise NotImplementedError("num_token_non_padded requires SM100 compact MoE routing")
    if plan.compact:
        return _moe_layer_mxfp8_compact(
            hidden, w13_fp8, sw13, w2_fp8, sw2, topk_ids, topk_w, plan,
            bias=bias, bias_scale=bias_scale, out=out, join=join, w13_interleaved=w13_interleaved,
            num_token_non_padded=num_token_non_padded,
        )
    slot_to_expert = None
    ps_fc1 = None
    ps_fc2 = None
    if major == 10:
        nk = (
            ([n_w, hidden_size] if plan.want_ps_fc1 else [])
            + ([hidden_size, inter] if plan.want_ps_fc2 else [])
        )
        masked_m, row_map, slot_of_flat, slots, shapes, _w = ops.moe_build_routing(
            topk_ids, num_experts, plan.m_cap, plan.want_slots, nk
        )
        if plan.want_slots:
            slot_to_expert = slots
        if plan.want_ps_fc1:
            ps_fc1 = shapes[0]
        if plan.want_ps_fc2:
            ps_fc2 = shapes[1 if plan.want_ps_fc1 else 0]
    elif plan.scatter:
        masked_m, row_map, slot_of_flat, _slots, _shapes, weight_of_slot = ops.moe_build_routing(
            topk_ids, num_experts, plan.m_cap, False, [], topk_w
        )
    else:
        masked_m, row_map, slot_of_flat, _slots, _shapes, _w = ops.moe_build_routing(
            topk_ids, num_experts, plan.m_cap
        )
    # Launch order (D2', see _moe_layer_mxfp8_compact): routing -> gather -> grouped FC1 -> [SiLU quant] ->
    # [torch fill] -> grouped FC2; the routing kernel is never a grouped GEMM's direct predecessor.
    hq, sh = ops.quantize_1x32_grouped_gather(hidden, slot_of_flat, topk, num_experts, plan.m_cap)
    if plan.fused_fc1:
        with routing_prewait_ok():
            dq, sd = ops.linear_mxfp8_grouped_masked_swiglu(
                hq, w13_fp8, sh, sw13, masked_m, plan.expected_m, plan.max_active_groups, slot_to_expert, ps_fc1
            )
    else:
        with routing_prewait_ok():
            gu = ops.linear_mxfp8_grouped_masked(
                hq, w13_fp8, sh, sw13, masked_m, plan.expected_m, plan.max_active_groups, slot_to_expert, ps_fc1
            )
        if w13_fp8.dtype == torch.uint8:
            from .._ops.quant import _silu_grouped_mxfp4
            dq, sd = _silu_grouped_mxfp4(gu, slot_of_flat, w13_interleaved)
        else:
            dq, sd = ops.silu_chunk_mul_quantize_1x32_grouped(gu, slot_of_flat, True, w13_interleaved)
    if plan.scatter:
        dst = out if out is not None else torch.empty(m, hidden_size, device=hidden.device, dtype=torch.bfloat16)
        if join is not None:
            join()
        if bias is None:
            dst.zero_()
        elif bias_scale is None:
            dst.copy_(bias)
        else:
            torch.mul(bias, bias_scale.unsqueeze(1), out=dst)
        with routing_prewait_ok():
            return ops.linear_mxfp8_grouped_masked_combine(
                dq, w2_fp8, sd, sw2, masked_m, row_map, weight_of_slot, dst, plan.expected_m, plan.max_active_groups
            )
    with routing_prewait_ok():
        dn = ops.linear_mxfp8_grouped_masked(
            dq, w2_fp8, sd, sw2, masked_m, plan.expected_m, plan.max_active_groups, slot_to_expert, ps_fc2
        )
    if join is not None:
        join()
    return ops.moe_combine(dn, slot_of_flat, topk_w, bias, bias_scale, out)


def moe_layer_mxfp8_sm120(
    hidden: torch.Tensor,
    w13_fp8: torch.Tensor,
    sw13: torch.Tensor,
    w2_fp8: torch.Tensor,
    sw2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    join=None,
    w13_interleaved: bool = False,
    fused_combine: bool = False,
) -> torch.Tensor:
    major = _require_grouped_arch(hidden)
    if major != 12:
        raise NotImplementedError(
            f"moe_layer_mxfp8_sm120 is the sm_120/121 grouped MXFP8 MoE layer; this device is sm_{major}0."
        )
    if hidden.dim() != 2 or hidden.dtype != torch.bfloat16:
        raise ValueError("hidden must be bf16 [M, HIDDEN]")
    if w13_fp8.dim() != 3 or w2_fp8.dim() != 3:
        raise ValueError("w13_fp8 must be [E, 2*INTER, HIDDEN] and w2_fp8 [E, HIDDEN, INTER]")
    if topk_ids.dim() != 2 or topk_w.dim() != 2:
        raise ValueError("topk_ids and topk_w must be [M, topk]")
    num_experts = int(w13_fp8.shape[0])
    two_inter = int(w13_fp8.shape[1])
    hidden_size = int(hidden.shape[1])
    inter = int(w2_fp8.shape[2])
    if w2_fp8.shape[0] != num_experts:
        raise ValueError("w13_fp8 and w2_fp8 must hold the same expert count")
    if two_inter != 2 * inter:
        raise ValueError("w13_fp8 must have 2*INTER rows per expert, INTER from w2_fp8")
    if w13_fp8.shape[2] != hidden_size or w2_fp8.shape[1] != hidden_size:
        raise ValueError("w13_fp8 and w2_fp8 must both be contracted over HIDDEN")
    m = int(hidden.shape[0])
    topk = int(topk_ids.shape[1])
    if int(topk_w.shape[0]) != m or int(topk_ids.shape[0]) != m:
        raise ValueError("topk_ids and topk_w must have one row per token of hidden")
    if int(topk_w.shape[1]) != topk:
        raise ValueError("topk_ids and topk_w must have the same topk")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("topk_ids must be int32 or int64")

    ids = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)).contiguous()
    wts = (topk_w if topk_w.dtype == torch.float32 else topk_w.to(torch.float32)).contiguous()
    x = hidden if hidden.is_contiguous() else hidden.contiguous()
    if bias is not None and (bias.dim() != 2 or bias.shape[0] != m or bias.shape[1] != hidden_size):
        raise ValueError("bias must be [M, HIDDEN]")
    if bias_scale is not None and bias_scale.numel() != m:
        raise ValueError("bias_scale must have one entry per token")
    if out is not None and (out.dim() != 2 or out.shape[0] != m or out.shape[1] != hidden_size or out.dtype != torch.bfloat16):
        raise ValueError("out must be bf16 [M, HIDDEN]")
    return _moe_layer_mxfp8(
        x, w13_fp8, sw13, w2_fp8, sw2, ids, wts,
        bias=bias, bias_scale=bias_scale, out=out, join=join,
        w13_interleaved=w13_interleaved, fused_combine=fused_combine,
    )


def _moe_block_overlap_enabled() -> bool:
    """Kept with exact name for contracts/0.3.0/tests/test_env_knobs.py compatibility."""
    return get_config().moe_block_overlap


def _shared_expert_mxfp8_sm120(hidden, w13_fp8, sw13, w2_fp8, sw2):
    ops = torch.ops.fish_scales_ops
    xq, sx = ops.quantize_1x32_packed(hidden, True)
    gu = ops.linear_mxfp8_raw(xq, w13_fp8, sx, sw13)
    hq, sh = ops.silu_chunk_mul_quantize_1x32(gu, True)
    return ops.linear_mxfp8_raw(hq, w2_fp8, sh, sw2)


def moe_block_mxfp8_sm120(
    hidden: torch.Tensor,
    router_weight: torch.Tensor,
    w13_fp8: torch.Tensor,
    sw13: torch.Tensor,
    w2_fp8: torch.Tensor,
    sw2: torch.Tensor,
    *,
    topk: int,
    renormalize: bool = True,
    num_token_non_padded: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    shared_w13_fp8: torch.Tensor | None = None,
    shared_sw13: torch.Tensor | None = None,
    shared_w2_fp8: torch.Tensor | None = None,
    shared_sw2: torch.Tensor | None = None,
    shared_gate_in_router: bool = False,
    w13_interleaved: bool = False,
    fused_combine: bool = False,
    shared_out: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    overlap_shared: bool | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    major = _require_grouped_arch(hidden)
    if major != 12:
        raise NotImplementedError(
            f"moe_block_mxfp8_sm120 is the sm_120/121 MoE block; this device is sm_{major}0."
        )
    if hidden.dim() != 2 or hidden.dtype != torch.bfloat16:
        raise ValueError("hidden must be bf16 [M, HIDDEN]")
    if router_weight.dim() != 2 or router_weight.dtype != torch.bfloat16:
        raise ValueError("router_weight must be bf16 [num_experts(+1), HIDDEN]")
    if router_weight.shape[1] != hidden.shape[1]:
        raise ValueError("router_weight must contract over HIDDEN")
    has_shared_weights = shared_w13_fp8 is not None
    if has_shared_weights and shared_out is not None:
        raise ValueError("pass either the shared expert's weights (the block runs it) or shared_out (the caller ran it), not both")
    if has_shared_weights and (shared_sw13 is None or shared_w2_fp8 is None or shared_sw2 is None):
        raise ValueError("the shared expert needs all four of its weight and scale tensors")
    num_experts = int(router_weight.shape[0]) - (1 if shared_gate_in_router else 0)
    num_local = int(w13_fp8.shape[0])
    if expert_map is None and num_local != num_experts:
        raise ValueError(
            f"the router selects over {num_experts} experts but this rank holds {num_local}; "
            f"an expert-parallel rank must pass expert_map (int32 [num_experts + 1]) so the ids "
            f"are remapped to its own range"
        )
    inter = int(w2_fp8.shape[2])
    if inter % 128 != 0:
        raise ValueError(
            f"INTER per rank is {inter}, which is not a multiple of 128: the 1x32 scale layout "
            f"blocks the K dimension by 128, so a tensor-parallel split has to keep INTER/tp a multiple of 128"
        )
    m = int(hidden.shape[0])
    x = hidden if hidden.is_contiguous() else hidden.contiguous()

    ids, weights, gate = moe_router_topk(
        x, router_weight, topk, renormalize=renormalize,
        with_shared_gate=shared_gate_in_router,
        num_token_non_padded=num_token_non_padded, expert_map=expert_map,
    )
    if shared_gate_in_router:
        shared_gate = gate
    join = None
    if has_shared_weights:
        if m > 0:
            overlap = _moe_block_overlap_enabled() if overlap_shared is None else bool(overlap_shared)
            if overlap:
                current = torch.cuda.current_stream(device=x.device)
                side = current_device_ctx(x.device).get_side_stream()
                side.wait_stream(current)
                x.record_stream(side)
                with torch.cuda.stream(side):
                    shared_out = _shared_expert_mxfp8_sm120(x, shared_w13_fp8, shared_sw13, shared_w2_fp8, shared_sw2)
                shared_out.record_stream(current)
                join = lambda: current.wait_stream(side)  # noqa: E731
            else:
                shared_out = _shared_expert_mxfp8_sm120(x, shared_w13_fp8, shared_sw13, shared_w2_fp8, shared_sw2)
        else:
            shared_out = x.new_empty((0, int(shared_w2_fp8.shape[0])))
    if shared_out is None and shared_gate is not None:
        raise ValueError("shared_gate needs a shared expert output to scale")

    return moe_layer_mxfp8_sm120(
        x, w13_fp8, sw13, w2_fp8, sw2, ids, weights,
        bias=shared_out, bias_scale=shared_gate, out=out,
        join=join, w13_interleaved=w13_interleaved, fused_combine=fused_combine,
    )
