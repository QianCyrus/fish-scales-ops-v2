"""Quantization & scale-repack raw ops backed by AOT CuTe-DSL TVM-FFI kernels."""
from __future__ import annotations

import torch

from .._align import require_bf16_vector_aligned
from .base import QuantBase, _leading_rows, ceil_div, check_cuda_bf16, require_contiguous_scale_2d
from .capabilities import BlackwellMXFP8QuantMixin, HopperQuantCapable, MXFP8QuantCapable
from .registry import QUANT_DISPATCHER, QuantSM90, QuantSM100, QuantSM120


def _require_mxfp8(backend: QuantBase, op: str) -> MXFP8QuantCapable:
    if not isinstance(backend, MXFP8QuantCapable):
        raise NotImplementedError(f"{op}: requires sm_100/sm_103 or sm_120/sm_121, got {backend.ctx.arch_label}")
    return backend


def _require_hopper_contract(backend: QuantBase) -> HopperQuantCapable:
    if not isinstance(backend, HopperQuantCapable):
        raise NotImplementedError(
            "quantize_1x128_contract is the activation quantizer of the sm_90 contract (fso.dense.quantize_activation); "
            f"this device is sm_{backend.sm_major}x, whose contract is MXFP8 1x32 (quantize_1x32_packed)"
        )
    return backend


def _require_hopper_grouped(backend: QuantBase, short_name: str) -> HopperQuantCapable:
    if not isinstance(backend, HopperQuantCapable):
        raise NotImplementedError(f"{short_name} is the sm_90 (H200) grouped path only")
    return backend


def _empty_1x32_packed_scale(sm_major: int, M: int, device: torch.device) -> torch.Tensor:
    if sm_major == 10:
        return torch.empty((0,), dtype=torch.int32, device=device)
    m_pad = (M + 3) & ~3
    return torch.empty((0, m_pad), dtype=torch.int32, device=device).t()


def quantize_1x32(x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    if not (x.is_cuda and x.dtype == torch.bfloat16):
        raise RuntimeError("x must be CUDA bf16")
    if x.dim() < 2:
        raise RuntimeError("x must be at least 2D")
    K = int(x.size(-1))
    if K & 31:
        raise RuntimeError("K must be a multiple of 32 (MXFP8 vec size)")
    op = "fish_scales_ops::quantize_1x32"
    backend = _require_mxfp8(QuantBase.for_device(x.device, op), op)
    if K == 0:
        m_pad = (_leading_rows(x) + 3) & ~3
        return (
            torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((m_pad, 0), dtype=torch.float32, device=x.device),
        )
    return backend.quantize_1x32(x, use_ue8m0)


def quantize_1x32_packed(x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    if not (x.is_cuda and x.dtype == torch.bfloat16):
        raise RuntimeError("x must be CUDA bf16")
    ndim = x.dim()
    if ndim < 2:
        raise RuntimeError("x must be at least 2D")
    K = int(x.size(-1))
    if K & 127:
        raise RuntimeError("K must be a multiple of 128 (packed scale needs 4 K-blocks per int32)")
    x_c = x if x.is_contiguous() else x.contiguous()
    M = _leading_rows(x_c)
    op = "fish_scales_ops::quantize_1x32_packed"
    raw_backend = QuantBase.for_device(x.device, op)
    backend = _require_mxfp8(raw_backend, op)
    if K == 0:
        return (
            torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
            _empty_1x32_packed_scale(raw_backend.sm_major, M, x.device),
        )
    if M > 0 and (x_c.data_ptr() & 7):
        require_bf16_vector_aligned(x_c, M, K, 8, op, "x")
    return backend.quantize_1x32_packed(x_c, M, K, x.shape, use_ue8m0)


def silu_chunk_mul_quantize_1x32(gu: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    if not (gu.is_cuda and gu.dtype == torch.bfloat16):
        raise RuntimeError("gu must be CUDA bf16")
    ndim = gu.dim()
    if ndim < 2:
        raise RuntimeError("gu must be at least 2D")
    two_inter = int(gu.size(-1))
    if two_inter & 1:
        raise RuntimeError("last dim must be even (gate || up)")
    inter = two_inter >> 1
    if inter & 127:
        raise RuntimeError("INTER must be a multiple of 128 (packed scale needs 4 K-blocks per int32)")
    gu_c = gu if gu.is_contiguous() else gu.contiguous()
    M = _leading_rows(gu_c)
    out_shape = (M, inter) if ndim == 2 else (*gu.shape[:-1], inter)
    op = "fish_scales_ops::silu_chunk_mul_quantize_1x32"
    raw_backend = QuantBase.for_device(gu.device, op)
    backend = _require_mxfp8(raw_backend, op)
    if inter == 0:
        return (
            torch.empty(out_shape, dtype=torch.float8_e4m3fn, device=gu.device),
            _empty_1x32_packed_scale(raw_backend.sm_major, M, gu.device),
        )
    if M > 0 and (gu_c.data_ptr() & 7):
        require_bf16_vector_aligned(gu_c, M, two_inter, 8, op, "gu")
    return backend.silu_chunk_mul_quantize_1x32(gu_c, M, inter, out_shape, use_ue8m0)


def quantize_1x128(x: torch.Tensor, use_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    check_cuda_bf16(x, "x", require_contig=True)
    if x.dim() < 2:
        raise RuntimeError("x must be at least 2D")
    backend = QuantBase.for_device(x.device, "fish_scales_ops::quantize_1x128")
    if int(x.size(-1)) == 0:
        m_pad = (_leading_rows(x) + 3) & ~3
        return (
            torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((m_pad, 0), dtype=torch.float32, device=x.device),
        )
    return backend.quantize_1x128(x, use_ue8m0)


def quantize_1x128_contract(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    check_cuda_bf16(x, "x", require_contig=True)
    if x.dim() != 2:
        raise ValueError(f"quantize_1x128_contract: x must be 2-D [M, K], got {x.dim()}-D")
    backend = _require_hopper_contract(QuantBase.for_device(x.device, "fish_scales_ops::quantize_1x128_contract"))
    if int(x.size(1)) == 0:
        M = int(x.size(0))
        m_pad = ceil_div(M, 4) * 4
        return (
            torch.empty((M, 0), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((m_pad, 0), dtype=torch.float32, device=x.device),
        )
    return backend.quantize_1x128_contract(x)


def rmsnorm_quantize_1x128_contract(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not (x.is_cuda and x.dtype == torch.bfloat16):
        raise ValueError("rmsnorm_quantize_1x128_contract: x must be a CUDA bfloat16 tensor")
    if x.dim() != 2:
        raise ValueError(f"rmsnorm_quantize_1x128_contract: x must be 2-D [M, K], got {x.dim()}-D")
    K = int(x.shape[1])
    if not (
        norm_weight.is_cuda
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.dim() == 1
        and int(norm_weight.shape[0]) == K
        and norm_weight.device == x.device
    ):
        raise ValueError(
            f"rmsnorm_quantize_1x128_contract: norm_weight must be CUDA bfloat16 [{K}] on {x.device}"
        )
    x_c = x if x.is_contiguous() else x.contiguous()
    nw_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    backend = QuantBase.for_device(x_c.device, "fish_scales_ops::rmsnorm_quantize_1x128_contract")
    if not isinstance(backend, HopperQuantCapable):
        raise NotImplementedError(
            f"rmsnorm_quantize_1x128_contract requires sm_90; got {backend.ctx.arch_label}"
        )
    return backend.rmsnorm_quantize_1x128_contract(x_c, nw_c, eps)


def quantize_1x128_packed(x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    check_cuda_bf16(x, "x", require_contig=True)
    ndim = x.dim()
    if ndim < 2:
        raise RuntimeError("x must be at least 2D")
    K = int(x.size(-1))
    if K & 127:
        raise RuntimeError(f"K must be a multiple of 128 (1x128 scale blocks); got K={K}")
    M = _leading_rows(x)
    op = "fish_scales_ops::quantize_1x128_packed"
    raw_backend = QuantBase.for_device(x.device, op)
    backend = _require_mxfp8(raw_backend, op)
    if K == 0:
        empty_s = (
            torch.empty((0,), dtype=torch.int32, device=x.device)
            if raw_backend.sm_major == 10
            else torch.empty(((M + 3) & ~3, 0), dtype=torch.int32, device=x.device)
        )
        return torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device), empty_s
    vec_bytes = 8 if ((K & 511) == 0) else 4
    if M > 0 and (x.data_ptr() & (vec_bytes - 1)):
        require_bf16_vector_aligned(x, M, K, vec_bytes, op, "x")
    return backend.quantize_1x128_packed(x, use_ue8m0)


def quantize_128x128(w: torch.Tensor, use_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    check_cuda_bf16(w, "w", require_contig=True)
    if w.dim() != 2:
        raise RuntimeError("w must be 2D")
    return QuantBase.for_device(w.device, "fish_scales_ops::quantize_128x128").quantize_128x128(w, use_ue8m0)


def repack_mxfp8_scales(scales_f32: torch.Tensor) -> torch.Tensor:
    if not (scales_f32.is_cuda and scales_f32.dtype == torch.float32):
        raise RuntimeError("scales must be CUDA fp32")
    if scales_f32.dim() != 2:
        raise RuntimeError("scales must be 2D [pad(M,4), K/32]")
    op = "fish_scales_ops::repack_mxfp8_scales"
    backend = _require_mxfp8(QuantBase.for_device(scales_f32.device, op), op)
    require_contiguous_scale_2d(scales_f32, op, "scales_f32")
    return backend.repack_mxfp8_scales(scales_f32)


def repack_fp8_act_scales(sx_f32: torch.Tensor, check: bool = True) -> torch.Tensor:
    if not (sx_f32.is_cuda and sx_f32.dtype == torch.float32):
        raise RuntimeError("sx_f32 must be CUDA fp32 (output of quantize_1x128(use_ue8m0=True))")
    if sx_f32.dim() != 2:
        raise RuntimeError("sx_f32 must be 2D [pad(M,4), K/128]")
    op = "fish_scales_ops::repack_fp8_act_scales"
    backend = _require_mxfp8(QuantBase.for_device(sx_f32.device, op), op)
    require_contiguous_scale_2d(sx_f32, op, "sx_f32")
    return backend.repack_fp8_act_scales(sx_f32, check)


def repack_fp8_wgt_scales(sw_f32: torch.Tensor, check: bool = True) -> torch.Tensor:
    if not (sw_f32.is_cuda and sw_f32.dtype == torch.float32):
        raise RuntimeError("sw_f32 must be CUDA fp32 (output of quantize_128x128)")
    if sw_f32.dim() != 2:
        raise RuntimeError("sw_f32 must be 2D [N/128, K/128]")
    op = "fish_scales_ops::repack_fp8_wgt_scales"
    backend = _require_mxfp8(QuantBase.for_device(sw_f32.device, op), op)
    require_contiguous_scale_2d(sw_f32, op, "sw_f32")
    return backend.repack_fp8_wgt_scales(sw_f32, check)


def _validate_grouped_gather_inputs(
    x: torch.Tensor,
    slot_of_flat: torch.Tensor,
    op_name: str,
) -> QuantBase:
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()):
        raise RuntimeError("x must be contiguous CUDA bf16" if op_name.endswith("gather") else "x must be CUDA bf16")
    if x.dim() != 2:
        raise RuntimeError("x must be 2D [M, K]")
    if not (slot_of_flat.is_cuda and slot_of_flat.dtype == torch.int32 and slot_of_flat.is_contiguous()):
        raise RuntimeError("slot_of_flat must be contiguous CUDA int32")
    if slot_of_flat.device != x.device:
        raise RuntimeError(f"{op_name}: every tensor must be on {x.device}")
    return QuantBase.for_device(x.device, op_name)


def quantize_1x32_grouped_gather(
    x: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk: int,
    num_groups: int,
    m_cap: int,
    use_ue8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    op_name = "fish_scales_ops::quantize_1x32_grouped_gather"
    backend = _require_mxfp8(_validate_grouped_gather_inputs(x, slot_of_flat, op_name), op_name)
    M, K = int(x.shape[0]), int(x.shape[1])
    if K % 128 != 0:
        raise RuntimeError("K must be a multiple of 128")
    if topk < 1:
        raise RuntimeError("topk must be >= 1")
    if m_cap < 1 or m_cap % 4 != 0:
        raise RuntimeError("m_cap must be a positive multiple of 4")
    if slot_of_flat.numel() != M * topk:
        raise RuntimeError("slot_of_flat must have M * topk entries")
    require_bf16_vector_aligned(x, M, K, 8, op_name, "x")
    x_q, packed = backend.alloc_grouped_gather_outputs(num_groups, m_cap, K, x.device)
    backend.run_grouped_gather(x, slot_of_flat, topk, num_groups, m_cap, use_ue8m0, x_q, packed, op_name)
    return x_q, packed


def quantize_1x32_grouped_gather_out(
    x: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk: int,
    num_groups: int,
    m_cap: int,
    use_ue8m0: bool,
    x_q: torch.Tensor,
    packed: torch.Tensor,
) -> None:
    op_name = "fish_scales_ops::quantize_1x32_grouped_gather_out"
    if not (x_q.is_cuda and x_q.dtype == torch.float8_e4m3fn and x_q.is_contiguous()):
        raise RuntimeError("x_q must be contiguous CUDA float8_e4m3fn")
    if not (packed.is_cuda and packed.dtype == torch.int32 and packed.is_contiguous()):
        raise RuntimeError("packed must be contiguous CUDA int32")
    if not (x.is_cuda and x.dtype == torch.bfloat16):
        raise RuntimeError("x must be CUDA bf16")
    if x.dim() != 2:
        raise RuntimeError("x must be 2D [M, K]")
    if not x.is_contiguous():
        raise RuntimeError("x must be contiguous")
    if not (slot_of_flat.is_cuda and slot_of_flat.dtype == torch.int32 and slot_of_flat.is_contiguous()):
        raise RuntimeError("slot_of_flat must be contiguous CUDA int32")
    dev = x.device
    if slot_of_flat.device != dev or x_q.device != dev or packed.device != dev:
        raise RuntimeError(f"{op_name}: every tensor must be on {dev}")
    backend = _require_mxfp8(QuantBase.for_device(dev, op_name), op_name)
    backend.run_grouped_gather(x, slot_of_flat, topk, num_groups, m_cap, use_ue8m0, x_q, packed, op_name)


def _silu_grouped_mxfp4(
    gu: torch.Tensor, slot_of_flat: torch.Tensor, pairwise: bool,
    dq: torch.Tensor | None = None, sd: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use full-range UE8M0 scaling for a separate Blackwell MXFP4 SwiGLU epilogue."""
    op = "fish_scales_ops::moe_layer"
    backend = _require_mxfp8(QuantBase.for_device(gu.device, op), op)
    if dq is None or sd is None:
        groups, m_cap, n = gu.shape
        dq, sd = backend.alloc_silu_grouped_outputs(groups, m_cap, n // 2, gu.device)
    backend.run_silu_grouped(gu, slot_of_flat, True, pairwise, dq, sd, op, allow_min_scale=True)
    return dq, sd


def silu_chunk_mul_quantize_1x32_grouped(
    gu: torch.Tensor,
    slot_of_flat: torch.Tensor,
    use_ue8m0: bool = True,
    pairwise: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    op_name = "fish_scales_ops::silu_chunk_mul_quantize_1x32_grouped"
    if not (gu.is_cuda and gu.dtype == torch.bfloat16 and gu.is_contiguous()):
        raise RuntimeError("gu must be contiguous CUDA bf16")
    if gu.dim() != 3:
        raise RuntimeError("gu must be 3D [G, m_cap, 2*INTER]")
    if not (slot_of_flat.is_cuda and slot_of_flat.dtype == torch.int32 and slot_of_flat.is_contiguous()):
        raise RuntimeError("slot_of_flat must be contiguous CUDA int32")
    if slot_of_flat.device != gu.device:
        raise RuntimeError(f"{op_name}: every tensor must be on {gu.device}")
    backend = _require_mxfp8(QuantBase.for_device(gu.device, op_name), op_name)
    G, m_cap, two_inter = int(gu.shape[0]), int(gu.shape[1]), int(gu.shape[2])
    if two_inter % 2 != 0:
        raise RuntimeError("last dim must be even (gate || up)")
    inter = two_inter // 2
    if inter % 128 != 0:
        raise RuntimeError("INTER must be a multiple of 128")
    if m_cap % 4 != 0:
        raise RuntimeError("m_cap must be a multiple of 4")
    if int(slot_of_flat.numel()) > 0:
        require_bf16_vector_aligned(gu, G * m_cap, two_inter, 16 if pairwise else 8, op_name, "gu")
    dq, sd = backend.alloc_silu_grouped_outputs(G, m_cap, inter, gu.device)
    backend.run_silu_grouped(gu, slot_of_flat, use_ue8m0, pairwise, dq, sd, op_name)
    return dq, sd


def silu_chunk_mul_quantize_1x32_grouped_out(
    gu: torch.Tensor,
    slot_of_flat: torch.Tensor,
    use_ue8m0: bool,
    pairwise: bool,
    dq: torch.Tensor,
    sd: torch.Tensor,
) -> None:
    op_name = "fish_scales_ops::silu_chunk_mul_quantize_1x32_grouped_out"
    if not (dq.is_cuda and dq.dtype == torch.float8_e4m3fn and dq.is_contiguous()):
        raise RuntimeError("dq must be contiguous CUDA float8_e4m3fn")
    if not (sd.is_cuda and sd.dtype == torch.int32 and sd.is_contiguous()):
        raise RuntimeError("sd must be contiguous CUDA int32")
    if not (gu.is_cuda and gu.dtype == torch.bfloat16 and gu.is_contiguous()):
        raise RuntimeError("gu must be contiguous CUDA bf16")
    if gu.dim() not in (2, 3):
        raise RuntimeError("gu must be 2D [R, 2*INTER] or 3D [G, m_cap, 2*INTER]")
    if not (slot_of_flat.is_cuda and slot_of_flat.dtype == torch.int32 and slot_of_flat.is_contiguous()):
        raise RuntimeError("slot_of_flat must be contiguous CUDA int32")
    dev = gu.device
    if slot_of_flat.device != dev or dq.device != dev or sd.device != dev:
        raise RuntimeError(f"{op_name}: every tensor must be on {dev}")
    backend = _require_mxfp8(QuantBase.for_device(dev, op_name), op_name)
    backend.run_silu_grouped(gu, slot_of_flat, use_ue8m0, pairwise, dq, sd, op_name)


def quantize_1x128_grouped_gather_sm90(
    x: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk: int,
    num_groups: int,
    m_cap: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    op = "fish_scales_ops::quantize_1x128_grouped_gather_sm90"
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()):
        raise RuntimeError("x must be contiguous CUDA bf16 [M, K]")
    if not (slot_of_flat.is_cuda and slot_of_flat.dtype == torch.int32 and slot_of_flat.is_contiguous()):
        raise RuntimeError("slot_of_flat must be contiguous CUDA int32")
    if slot_of_flat.device != x.device:
        raise RuntimeError(f"{op}: slot_of_flat must be on {x.device}")
    backend = _require_hopper_grouped(QuantBase.for_device(x.device, op), "quantize_1x128_grouped_gather_sm90")
    if int(x.shape[1]) == 0:
        mc = int(m_cap)
        if mc < 1 or mc % 4 != 0:
            raise RuntimeError("m_cap must be a positive multiple of 4")
        if slot_of_flat.numel() != int(x.shape[0]) * int(topk):
            raise RuntimeError("slot_of_flat must be [M*topk]")
        return (
            torch.empty((int(num_groups), mc, 0), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((int(num_groups), 0, mc), dtype=torch.float32, device=x.device),
        )
    return backend.quantize_1x128_grouped_gather_sm90(x, slot_of_flat, topk, num_groups, m_cap)


def quantize_1x128_sorted_gather_sm90(
    x: torch.Tensor,
    flat_to_sorted: torch.Tensor,
    p_max: int,
    topk: int,
    x_q: torch.Tensor | None = None,
    sa: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw 1x128 sorted gather op (native sm_90 pair/token kernels; alignment-checked fallback on sm_100/sm_120)."""
    op = "fish_scales_ops::quantize_1x128_sorted_gather_sm90"
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()):
        raise RuntimeError("x must be contiguous CUDA bf16 [M, K]")
    if not (flat_to_sorted.is_cuda and flat_to_sorted.dtype == torch.int32 and flat_to_sorted.is_contiguous()):
        raise RuntimeError("flat_to_sorted must be contiguous CUDA int32")
    if flat_to_sorted.device != x.device:
        raise RuntimeError(f"{op}: flat_to_sorted must be on {x.device}")
    return QuantBase.for_device(x.device, op).quantize_1x128_sorted_gather_sm90(
        x, flat_to_sorted, p_max, topk, x_q, sa
    )


def silu_chunk_mul_quantize_1x128_grouped_sm90(
    gu: torch.Tensor,
    slot_of_flat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    op = "fish_scales_ops::silu_chunk_mul_quantize_1x128_grouped_sm90"
    if not (gu.is_cuda and gu.dtype == torch.bfloat16 and gu.dim() == 3 and gu.is_contiguous()):
        raise RuntimeError("gu must be contiguous CUDA bf16 [G, m_cap, 2*INTER]")
    if not (slot_of_flat.is_cuda and slot_of_flat.dtype == torch.int32 and slot_of_flat.is_contiguous()):
        raise RuntimeError("slot_of_flat must be contiguous CUDA int32")
    if slot_of_flat.device != gu.device:
        raise RuntimeError(f"{op}: slot_of_flat must be on {gu.device}")
    backend = _require_hopper_grouped(
        QuantBase.for_device(gu.device, op), "silu_chunk_mul_quantize_1x128_grouped_sm90"
    )
    G, mc, two_inter = int(gu.shape[0]), int(gu.shape[1]), int(gu.shape[2])
    if two_inter == 0 or mc == 0 or G == 0:
        if mc % 4 != 0:
            raise RuntimeError("m_cap must be a multiple of 4")
        if two_inter % 2 != 0 or (two_inter // 2) % 128 != 0:
            raise RuntimeError("INTER must be a multiple of 128")
        inter = two_inter // 2
        return (
            torch.empty((G, mc, inter), dtype=torch.float8_e4m3fn, device=gu.device),
            torch.empty((G, inter // 128, mc), dtype=torch.float32, device=gu.device),
        )
    return backend.silu_chunk_mul_quantize_1x128_grouped_sm90(gu, slot_of_flat)


def silu_chunk_mul_quantize_1x128_sorted_sm90(
    gu: torch.Tensor,
    flat_to_sorted: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    op = "fish_scales_ops::silu_chunk_mul_quantize_1x128_sorted_sm90"
    if not (gu.is_cuda and gu.dtype == torch.bfloat16 and gu.dim() == 2 and gu.is_contiguous()):
        raise RuntimeError("gu must be contiguous CUDA bf16 [P_max, 2*INTER]")
    if not (flat_to_sorted.is_cuda and flat_to_sorted.dtype == torch.int32 and flat_to_sorted.is_contiguous()):
        raise RuntimeError("flat_to_sorted must be contiguous CUDA int32")
    if flat_to_sorted.device != gu.device:
        raise RuntimeError(f"{op}: flat_to_sorted must be on {gu.device}")
    backend = _require_hopper_grouped(
        QuantBase.for_device(gu.device, op), "silu_chunk_mul_quantize_1x128_sorted_sm90"
    )
    P_max, two_inter = int(gu.shape[0]), int(gu.shape[1])
    if two_inter == 0 or P_max == 0:
        if two_inter % 2 != 0 or (two_inter // 2) % 128 != 0:
            raise RuntimeError("INTER must be a multiple of 128")
        inter = two_inter // 2
        sfa_ld = ceil_div(P_max, 4) * 4
        return (
            torch.empty((P_max, inter), dtype=torch.float8_e4m3fn, device=gu.device),
            torch.empty((inter // 128, sfa_ld), dtype=torch.float32, device=gu.device),
        )
    return backend.silu_chunk_mul_quantize_1x128_sorted_sm90(gu, flat_to_sorted)


__all__ = [
    "QUANT_DISPATCHER",
    "QuantBase",
    "QuantSM90",
    "QuantSM100",
    "QuantSM120",
    "BlackwellMXFP8QuantMixin",
    "HopperQuantCapable",
    "MXFP8QuantCapable",
    "quantize_1x32",
    "quantize_1x32_packed",
    "silu_chunk_mul_quantize_1x32",
    "quantize_1x128",
    "quantize_1x128_contract",
    "quantize_1x128_packed",
    "quantize_128x128",
    "repack_mxfp8_scales",
    "repack_fp8_act_scales",
    "repack_fp8_wgt_scales",
    "quantize_1x32_grouped_gather",
    "quantize_1x32_grouped_gather_out",
    "silu_chunk_mul_quantize_1x32_grouped",
    "silu_chunk_mul_quantize_1x32_grouped_out",
    "quantize_1x128_grouped_gather_sm90",
    "quantize_1x128_sorted_gather_sm90",
    "silu_chunk_mul_quantize_1x128_grouped_sm90",
    "silu_chunk_mul_quantize_1x128_sorted_sm90",
]
