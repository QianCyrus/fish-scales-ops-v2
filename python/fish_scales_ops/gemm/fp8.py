"""1x128 / 128x128 FP8 ops — quantize, GEMM, scale repack, and sm_90 compat helpers."""
from __future__ import annotations

import torch

from .._core.config import fc2_swap_enabled, get_config
from .._core.device_ctx import current_device_ctx, get_device_ctx
from . import _epilogue


def _tensor_sm_major(t=None) -> int:
    if isinstance(t, torch.Tensor) and t.is_cuda:
        return get_device_ctx(t.device).sm_major
    return current_device_ctx().sm_major


def _require_sm90_grouped(t, msg: str = "sm_90 (H200) grouped path only") -> None:
    if _tensor_sm_major(t) != 9:
        raise NotImplementedError(msg)


def _sm90_act_scale(sx: torch.Tensor) -> torch.Tensor:
    if sx.dim() == 2 and sx.shape[1] > 1 and sx.stride() == (1, sx.shape[0]):
        mp, kb = sx.shape
        return sx.t().view(kb * mp).view(mp, kb)
    return sx.contiguous()


def linear_fp8(
    x_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """Block-scaled FP8 GEMM y = x_fp8 @ w_fp8^T with 1x128 / 128x128 scales and optional fused epilogue.

    Precondition (sm_100 / sm_103 with pre-packed int32 ``sw``): the GEMM may start reading ``w_fp8`` / ``sw`` via
    TMA before ``griddepcontrol.wait`` while the previous kernel on the stream is still finishing. Weights and
    pre-packed int32 scales must already be in place before the call (prepared at load time); do not write them
    and immediately call this op on the same stream. Any copy needed for non-contiguous ``w_fp8`` or 1-D strided
    int32 ``sw`` is performed inside the sm_100 backend with ``weights_ready=False``.
    """
    major = _tensor_sm_major(x_fp8)
    if major == 9 and (sx.dtype != torch.float32 or sw.dtype != torch.float32):
        raise ValueError(
            "linear_fp8 on sm_90 takes FP32 scales from quantize_1x128_fp8 / quantize_128x128_fp8; "
            f"got sx {sx.dtype} and sw {sw.dtype}. The int32 pre-packed scales are the Blackwell "
            "(sm_100/103, sm_120/121) layout."
        )
    epilogue = None
    if bias is not None or residual is not None or activation is not None:
        m = int(x_fp8.shape[0]) if x_fp8.dim() == 2 else -1
        epilogue = _epilogue.make(
            "linear_fp8",
            m=m,
            n=int(w_fp8.shape[0]),
            device=w_fp8.device,
            bias=bias,
            residual=residual,
            activation=activation,
        )
        route_key = "sm100.mxfp8" if major == 10 else ("sm120.fp8" if major == 12 else "sm90")
        _epilogue.require(route_key, epilogue, "linear_fp8")
    # On sm_100/sm_103, pass w_fp8 and int32 sw through uncopied so DenseSM100.linear_fp8 performs any needed
    # .contiguous() copy itself and disables pre-wait PDL TMA weight prefetch (weights_ready=False). Copying here
    # would hand fresh contiguous buffers to the op and hide the copy kernel from the backend.
    w_arg = w_fp8 if major == 10 else w_fp8.contiguous()
    sw_arg = sw if (major == 10 and sw.dtype == torch.int32) else sw.contiguous()
    return torch.ops.fish_scales_ops.linear_fp8(
        x_fp8.contiguous(),
        w_arg,
        _sm90_act_scale(sx) if major == 9 else sx.contiguous(),
        sw_arg,
        *(() if epilogue is None else _epilogue.raw_args(epilogue)),
    )


def quantize_1x128_fp8(
    x: torch.Tensor,
    use_ue8m0: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_ue8m0 is None:
        use_ue8m0 = _tensor_sm_major(x) >= 10
    return torch.ops.fish_scales_ops.quantize_1x128(x.contiguous(), use_ue8m0)


def _require_blackwell_scale_layout(name: str, tensor=None) -> None:
    major = _tensor_sm_major(tensor)
    if major < 10:
        raise NotImplementedError(
            f"{name} produces the int32 UE8M0 scale layout of the Blackwell GEMMs "
            f"(sm_100/103, sm_120/121); this device is sm_{major}x. On sm_90 pass the FP32 "
            "scales of quantize_1x128_fp8 / quantize_128x128_fp8 to linear_fp8 directly."
        )


def quantize_1x128_fp8_packed(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _require_blackwell_scale_layout("quantize_1x128_fp8_packed", x)
    return torch.ops.fish_scales_ops.quantize_1x128_packed(x.contiguous(), True)


def quantize_128x128_fp8(
    w: torch.Tensor,
    use_ue8m0: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_ue8m0 is None:
        use_ue8m0 = _tensor_sm_major(w) >= 10
    return torch.ops.fish_scales_ops.quantize_128x128(w.contiguous(), use_ue8m0)


def repack_fp8_act_scales(sx_f32: torch.Tensor) -> torch.Tensor:
    _require_blackwell_scale_layout("repack_fp8_act_scales", sx_f32)
    return torch.ops.fish_scales_ops.repack_fp8_act_scales(sx_f32)


def repack_fp8_wgt_scales(sw_f32: torch.Tensor) -> torch.Tensor:
    _require_blackwell_scale_layout("repack_fp8_wgt_scales", sw_f32)
    return torch.ops.fish_scales_ops.repack_fp8_wgt_scales(sw_f32)


def linear_qx(
    x_bf16: torch.Tensor,
    w_fp8: torch.Tensor,
    sw: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    epilogue = None
    if bias is not None or residual is not None or activation is not None:
        major = _tensor_sm_major(x_bf16)
        epilogue = _epilogue.make(
            "linear_qx",
            m=int(x_bf16.shape[0]) if x_bf16.dim() == 2 else -1,
            n=int(w_fp8.shape[0]),
            device=w_fp8.device,
            bias=bias,
            residual=residual,
            activation=activation,
        )
        if major in (9, 12):
            _epilogue.require("sm120.fp8" if major == 12 else "sm90", epilogue, "linear_qx")
        return torch.ops.fish_scales_ops.linear_qx(
            x_bf16.contiguous(),
            w_fp8.contiguous(),
            sw.contiguous(),
            *_epilogue.raw_args(epilogue),
        )
    return torch.ops.fish_scales_ops.linear_qx(
        x_bf16.contiguous(),
        w_fp8.contiguous(),
        sw.contiguous(),
    )


# ---------------------------------------------------------------------------
# sm_90 grouped compat wrappers (exact signatures & sm_120 refusals)
# ---------------------------------------------------------------------------

def linear_fp8_grouped_masked(a_fp8, w_fp8, sa, sw, masked_m, expected_m):
    _require_sm90_grouped(
        a_fp8,
        "linear_fp8_grouped_masked is the sm_90 (H200) grouped path; sm_120 uses the MXFP8 grouped path",
    )
    return torch.ops.fish_scales_ops.linear_fp8_grouped_masked(a_fp8, w_fp8, sa, sw, masked_m, expected_m)


def quantize_1x128_grouped_gather_sm90(x, slot_of_flat, topk, num_groups, m_cap):
    _require_sm90_grouped(x)
    return torch.ops.fish_scales_ops.quantize_1x128_grouped_gather_sm90(
        x.contiguous(), slot_of_flat, topk, num_groups, m_cap
    )


def silu_chunk_mul_quantize_1x128_grouped_sm90(gu, slot_of_flat):
    _require_sm90_grouped(gu)
    return torch.ops.fish_scales_ops.silu_chunk_mul_quantize_1x128_grouped_sm90(gu, slot_of_flat)


def linear_fp8_grouped_contiguous(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m):
    _require_sm90_grouped(a_fp8)
    return torch.ops.fish_scales_ops.linear_fp8_grouped_contiguous(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m
    )


def linear_fp8_grouped_contiguous_2wg(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m):
    _require_sm90_grouped(a_fp8)
    return torch.ops.fish_scales_ops.linear_fp8_grouped_contiguous_2wg(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m
    )


def linear_fp8_grouped_contiguous_swiglu(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m):
    _require_sm90_grouped(a_fp8)
    return torch.ops.fish_scales_ops.linear_fp8_grouped_contiguous_swiglu(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m, expected_m
    )


def linear_fp8_grouped_contiguous_swapab(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m):
    _require_sm90_grouped(a_fp8)
    return torch.ops.fish_scales_ops.linear_fp8_grouped_contiguous_swapab(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m
    )


def linear_fp8_grouped_contiguous_swapab_pair(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m):
    _require_sm90_grouped(a_fp8)
    return torch.ops.fish_scales_ops.linear_fp8_grouped_contiguous_swapab_pair(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m
    )


def linear_fp8_grouped_contiguous_swapab_swiglu(a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m):
    _require_sm90_grouped(a_fp8)
    return torch.ops.fish_scales_ops.linear_fp8_grouped_contiguous_swapab_swiglu(
        a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n, expected_m
    )


def quantize_1x128_sorted_gather_sm90(x, flat_to_sorted, p_max, topk):
    _require_sm90_grouped(x)
    return torch.ops.fish_scales_ops.quantize_1x128_sorted_gather_sm90(x.contiguous(), flat_to_sorted, p_max, topk)


def silu_chunk_mul_quantize_1x128_sorted_sm90(gu, flat_to_sorted):
    _require_sm90_grouped(gu)
    return torch.ops.fish_scales_ops.silu_chunk_mul_quantize_1x128_sorted_sm90(gu, flat_to_sorted)


def quantize_moe_weights_1x128_fp8_sm90(w):
    _require_sm90_grouped(w)
    if w.dim() != 3:
        raise ValueError("w must be [G, N, K]")
    G, N, K = w.shape
    if N % 128 != 0 or K % 128 != 0:
        raise ValueError("N and K must be multiples of 128")
    w_fp8 = torch.empty(G, N, K, device=w.device, dtype=torch.float8_e4m3fn)
    sw = torch.empty(G, N // 128, K // 128, device=w.device, dtype=torch.float32)
    for g in range(G):
        q, s = torch.ops.fish_scales_ops.quantize_128x128(w[g].contiguous(), False)
        w_fp8[g].copy_(q)
        sw[g].copy_(s)
    return w_fp8, sw


MOE_SWAP_BLOCK_N_CASCADE = ((12, 16), (24, 32))


def moe_swap_ab_block_n(M, num_experts, topk):
    from .._core.config import swap_bn_override

    forced = swap_bn_override()
    if forced is not None:
        return None if forced == 0 else forced
    rows = int(M) * int(topk) / float(num_experts)
    for max_rows, block_n in MOE_SWAP_BLOCK_N_CASCADE:
        if rows <= max_rows:
            return block_n
    return None


def moe_swap_ab_max_m(num_experts, topk):
    return (MOE_SWAP_BLOCK_N_CASCADE[-1][0] * int(num_experts)) // int(topk)


_SM90_REGION_ALIGN = 1024


def _sm90_region(p_max, hidden, inter, fused_fc1):
    a = _SM90_REGION_ALIGN
    ld = (p_max + 3) // 4 * 4
    sh_off = (p_max * hidden + a - 1) // a * a
    end = sh_off + 4 * (hidden // 128) * ld
    gu_off = -1
    if not fused_fc1:
        gu_off = (end + a - 1) // a * a
        end = gu_off + 2 * p_max * 2 * inter
    return sh_off, gu_off, max(end, 2 * p_max * hidden)


def _sm90_layer_plan(M, num_experts, topk, hidden, inter):
    rows = int(M) * int(topk)
    expected_m = max(1, (rows + num_experts - 1) // num_experts)
    block_n = moe_swap_ab_block_n(M, num_experts, topk)
    use_swap = block_n is not None
    block = block_n if use_swap else 64
    active_max = min(rows, int(num_experts))
    p_max = (rows + active_max * (block - 1) + block - 1) // block * block
    fused_fc1 = ((2 * int(inter)) % 256 == 0 and int(hidden) % 128 == 0 and get_config().fc1_fused)
    return expected_m, use_swap, block, p_max, fused_fc1


def moe_layer_transient_bytes_sm90(tokens, num_experts, topk, hidden, inter):
    for name, v in (("tokens", tokens), ("num_experts", num_experts), ("topk", topk), ("hidden", hidden), ("inter", inter)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise ValueError(f"moe_layer_transient_bytes_sm90: {name} must be a non-negative int, got {v!r}")
    if tokens == 0:
        return 0
    if num_experts < 1 or topk < 1 or hidden < 128 or inter < 128 or hidden % 128 or inter % 128:
        raise ValueError(
            "moe_layer_transient_bytes_sm90: needs num_experts >= 1, topk >= 1 and positive hidden and inter "
            f"multiples of 128, got num_experts={num_experts}, topk={topk}, hidden={hidden}, inter={inter}"
        )

    def a(nbytes):
        n = int(nbytes)
        if n <= 0:
            return 0
        r = (n + 511) // 512 * 512
        return r + (1 << 20) if r > (1 << 20) else r

    _, _, _, p_max, fused_fc1 = _sm90_layer_plan(tokens, num_experts, topk, hidden, inter)
    ld = (p_max + 3) // 4 * 4
    total = a(4 * p_max) + a(4 * tokens * topk) + a(4)
    total += a(_sm90_region(p_max, hidden, inter, fused_fc1)[2])
    total += a(p_max * inter) + a(4 * (inter // 128) * ld)
    total += a(2 * tokens * hidden)
    return total


def _sm90_fc2_swap(use_swap: bool) -> bool:
    if use_swap:
        return True
    return fc2_swap_enabled()


def moe_layer_fp8_sm90(hidden, w13_fp8, sw13, w2_fp8, sw2, topk_ids, topk_w):
    _require_sm90_grouped(hidden, "moe_layer_fp8_sm90 is the sm_90 (H200) grouped path")
    ops = torch.ops.fish_scales_ops
    M = int(hidden.shape[0])
    E = int(w13_fp8.shape[0])
    topk = int(topk_ids.shape[1])
    H = int(w13_fp8.shape[2])
    I = int(w13_fp8.shape[1]) // 2
    expected_m, use_swap, block, _, fused_fc1 = _sm90_layer_plan(M, E, topk, H, I)

    se, fts, _ = ops.moe_build_sorted(topk_ids, E, block)
    p_max = int(se.shape[0])
    sh_off, gu_off, region_bytes = _sm90_region(p_max, H, I, fused_fc1)
    region = torch.empty(region_bytes, device=hidden.device, dtype=torch.uint8)
    ld = (p_max + 3) // 4 * 4
    hq = region[: p_max * H].view(torch.float8_e4m3fn).view(p_max, H)
    sh = region[sh_off : sh_off + 4 * (H // 128) * ld].view(torch.float32).view(H // 128, ld)
    ops.quantize_1x128_sorted_gather_sm90(hidden.contiguous(), fts, p_max, topk, x_q=hq, sa=sh)
    if fused_fc1:
        if use_swap:
            dq, sd = ops.linear_fp8_grouped_contiguous_swapab_swiglu(hq, w13_fp8, sh, sw13, se, block, expected_m)
        else:
            dq, sd = ops.linear_fp8_grouped_contiguous_swiglu(hq, w13_fp8, sh, sw13, se, block, expected_m)
    else:
        gu = region[gu_off : gu_off + 2 * p_max * 2 * I].view(torch.bfloat16).view(p_max, 2 * I)
        if use_swap:
            ops.linear_fp8_grouped_contiguous_swapab(hq, w13_fp8, sh, sw13, se, block, expected_m, out=gu)
        else:
            ops.linear_fp8_grouped_contiguous(hq, w13_fp8, sh, sw13, se, block, expected_m, out=gu)
        dq, sd = ops.silu_chunk_mul_quantize_1x128_sorted_sm90(gu, fts)
    dn = region[: 2 * p_max * H].view(torch.bfloat16).view(p_max, H)
    if _sm90_fc2_swap(use_swap):
        ops.linear_fp8_grouped_contiguous_swapab(dq, w2_fp8, sd, sw2, se, block, expected_m, out=dn)
    else:
        ops.linear_fp8_grouped_contiguous(dq, w2_fp8, sd, sw2, se, block, expected_m, out=dn)
    return ops.moe_combine_sorted(dn, fts, topk_w)
