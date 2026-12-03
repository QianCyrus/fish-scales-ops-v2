"""Phase 2: Quantization & scale-repack raw ops backed by AOT CuTe-DSL TVM-FFI kernels."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .._core.device_ctx import device_guard, get_device_ctx
from .._core.fast_divmod import fast_divmod_u32_params
from .._core.loader import get_kernel
from .._core.routing import quant_gather_scatter_mode, quant_pdl_flag
from ._align import require_bf16_vector_aligned, require_out_aligned


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _check_cuda_bf16(t: torch.Tensor, name: str, require_contig: bool = True) -> None:
    if not t.is_cuda:
        raise RuntimeError(f"{name} must be on CUDA")
    if t.dtype != torch.bfloat16:
        raise RuntimeError(f"{name} must be bf16")
    if require_contig and not t.is_contiguous():
        raise RuntimeError(f"{name} must be contiguous")


def _check_scales_are_ue8m0(s_f32: torch.Tensor, what: str) -> None:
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


_KERNEL_CACHE: dict[str, object] = {}
_GRID_PARAMS_CACHE: dict[int, tuple[int, int, int, int]] = {}  # dev_idx -> (sm_major, flat_cap, stride_cap, pdl)


def _quant_fast_ctx(device: torch.device, op: str) -> tuple[int, int, int, int]:
    """Cached per-device (sm_major, flat_cap, stride_cap, pdl) for hot quant paths."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _GRID_PARAMS_CACHE.get(idx)
    if cached is not None:
        if cached[0] not in (10, 12):
            raise NotImplementedError(f"{op}: requires sm_100/sm_103 or sm_120/sm_121")
        return cached
    ctx = get_device_ctx(device)
    if ctx.sm_major not in (10, 12):
        raise NotImplementedError(f"{op}: requires sm_100/sm_103 or sm_120/sm_121, got {ctx.arch_label}")
    from .._core.loader import get_tuning_table
    q_cfg = get_tuning_table(ctx.sm_major)["families"]["quant"]
    wave = max(1, ctx.sm_count) * 6
    flat_cap = wave * int(q_cfg["flat_max_waves"])
    stride_cap = wave * int(q_cfg["stride_waves"])
    pdl = quant_pdl_flag(ctx.sm_major)
    res = (ctx.sm_major, flat_cap, stride_cap, pdl)
    _GRID_PARAMS_CACHE[idx] = res
    return res


def _fast_grid(total_warps: int, flat_cap: int, stride_cap: int) -> int:
    ctas = (total_warps + 7) >> 3
    if ctas < 1:
        return 1
    if ctas <= flat_cap:
        return ctas
    return stride_cap if ctas > stride_cap else ctas


def _cached_kernel(name: str):
    fn = _KERNEL_CACHE.get(name)
    if fn is None:
        fn = get_kernel(name)
        _KERNEL_CACHE[name] = fn
    return fn


def _require_blackwell_quant(op: str, device: torch.device):
    ctx = get_device_ctx(device)
    if ctx.sm_major not in (10, 12):
        raise NotImplementedError(f"{op}: requires sm_100/sm_103 or sm_120/sm_121, got {ctx.arch_label}")
    return ctx


def _require_quant_arch(op: str, device: torch.device, allowed: tuple[int, ...] = (9, 10, 12)):
    ctx = get_device_ctx(device)
    if ctx.sm_major not in allowed:
        arches = "/".join(f"sm_{a}0" for a in allowed)
        raise NotImplementedError(f"{op}: requires {arches}, got {ctx.arch_label}")
    return ctx


def _suffix(sm_major: int) -> str:
    if sm_major == 9:
        return "sm90"
    return "sm100" if sm_major == 10 else "sm120"


def _sm90_quant_fast_ctx(device: torch.device) -> tuple[int, int, int, int]:
    """Cached per-device (sm_count, flat_cap, stride_cap, pdl) for hot sm_90 quant paths."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _GRID_PARAMS_CACHE.get(idx)
    if cached is not None and cached[0] == 9:
        ctx = get_device_ctx(device)
        return ctx.sm_count, cached[1], cached[2], cached[3]
    ctx = get_device_ctx(device)
    from .._core.loader import get_tuning_table

    q_cfg = get_tuning_table(9)["families"]["quant"]
    wave = max(1, ctx.sm_count) * 8
    flat_cap = wave * int(q_cfg["flat_max_waves"])
    stride_cap = wave * int(q_cfg["stride_waves"])
    pdl = quant_pdl_flag(9)
    _GRID_PARAMS_CACHE[idx] = (9, flat_cap, stride_cap, pdl)
    return ctx.sm_count, flat_cap, stride_cap, pdl


# -----------------------------------------------------------------------------
# Dense MXFP8 1x32 quantizers
# -----------------------------------------------------------------------------

def quantize_1x32(x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    if not (x.is_cuda and x.dtype == torch.bfloat16):
        raise RuntimeError("x must be CUDA bf16")
    ndim = x.dim()
    if ndim < 2:
        raise RuntimeError("x must be at least 2D")
    K = x.size(-1)
    if K & 31:
        raise RuntimeError("K must be a multiple of 32 (MXFP8 vec size)")
    dev = x.device
    sm_maj, flat_cap, stride_cap, pdl = _quant_fast_ctx(dev, "fish_scales_ops::quantize_1x32")

    x_c = x if x.is_contiguous() else x.contiguous()
    M = x_c.size(0) if ndim == 2 else (x_c.numel() // K)
    m_pad = (M + 3) & ~3
    k_blocks = K >> 5

    x_q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=dev)
    scales = torch.empty((m_pad, k_blocks), dtype=torch.float32, device=dev)
    if M > 0:
        if sm_maj == 12 and (K & 255) == 0 and (x_c.data_ptr() & 15) == 0 and (x_q.data_ptr() & 7) == 0:
            work_warps = m_pad * (K >> 8)
        else:
            work_warps = m_pad * k_blocks
        grid_x = _fast_grid(work_warps, flat_cap, stride_cap)
        with device_guard(dev):
            _cached_kernel(f"quantize_1x32_fp32_{_suffix(sm_maj)}")(
                x_c.view(-1).view(torch.uint16),
                x_q.view(-1).view(torch.uint8),
                scales.view(-1),
                M,
                K,
                m_pad,
                1 if use_ue8m0 else 0,
                grid_x,
                pdl,
            )
    return x_q, scales


def quantize_1x32_packed(x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    if not (x.is_cuda and x.dtype == torch.bfloat16):
        raise RuntimeError("x must be CUDA bf16")
    ndim = x.dim()
    if ndim < 2:
        raise RuntimeError("x must be at least 2D")
    K = x.size(-1)
    if K & 127:
        raise RuntimeError("K must be a multiple of 128 (packed scale needs 4 K-blocks per int32)")
    dev = x.device
    x_c = x if x.is_contiguous() else x.contiguous()
    M = x_c.size(0) if ndim == 2 else (x_c.numel() // K)
    if M > 0 and (x_c.data_ptr() & 7):
        require_bf16_vector_aligned(x_c, M, K, 8, "fish_scales_ops::quantize_1x32_packed", "x")
    sm_maj, flat_cap, stride_cap, pdl = _quant_fast_ctx(dev, "fish_scales_ops::quantize_1x32_packed")

    k_blocks_out = K >> 7
    x_q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=dev)

    if sm_maj == 10:
        m_pad = (M + 127) & ~127
        packed = torch.empty((m_pad * k_blocks_out,), dtype=torch.int32, device=dev)
        if M > 0:
            if use_ue8m0 and (x_c.data_ptr() & 15) == 0 and (x_q.data_ptr() & 15) == 0:
                grid_x = ((m_pad * k_blocks_out * 8) + 255) >> 8
                with device_guard(dev):
                    _cached_kernel("quantize_1x32_packed_wide_sm100")(
                        x_c.view(-1).view(torch.uint32),
                        x_q.view(-1).view(torch.uint32),
                        packed,
                        M,
                        K,
                        m_pad,
                        1 if use_ue8m0 else 0,
                        grid_x,
                        pdl,
                    )
            else:
                require_bf16_vector_aligned(x_c, M, K, 8, "fish_scales_ops::quantize_1x32_packed", "x")
                iters = 2 if ((k_blocks_out & 1) == 0) else 1
                grid_x = _fast_grid(m_pad * (k_blocks_out // iters), flat_cap, stride_cap)
                with device_guard(dev):
                    _cached_kernel("quantize_1x32_packed_narrow_sm100")(
                        x_c.view(-1).view(torch.int64),
                        x_q.view(-1).view(torch.int32),
                        packed,
                        M,
                        K,
                        m_pad,
                        1 if use_ue8m0 else 0,
                        iters,
                        grid_x,
                        pdl,
                    )
        return x_q, packed

    m_pad = (M + 3) & ~3
    packed_km = torch.empty((k_blocks_out, m_pad), dtype=torch.int32, device=dev)

    if M > 0:
        iters = 2 if ((k_blocks_out & 1) == 0) else 1
        grid_x = _fast_grid(m_pad * (k_blocks_out // iters), flat_cap, stride_cap)
        with device_guard(dev):
            _cached_kernel("quantize_1x32_packed_sm120")(
                x_c.view(-1).view(torch.int64),
                x_q.view(-1).view(torch.int32),
                packed_km.view(-1),
                M,
                K,
                m_pad,
                1 if use_ue8m0 else 0,
                iters,
                grid_x,
                pdl,
            )
    return x_q, packed_km.t()


def silu_chunk_mul_quantize_1x32(gu: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    if not (gu.is_cuda and gu.dtype == torch.bfloat16):
        raise RuntimeError("gu must be CUDA bf16")
    ndim = gu.dim()
    if ndim < 2:
        raise RuntimeError("gu must be at least 2D")
    two_inter = gu.size(-1)
    if two_inter & 1:
        raise RuntimeError("last dim must be even (gate || up)")
    inter = two_inter >> 1
    if inter & 127:
        raise RuntimeError("INTER must be a multiple of 128 (packed scale needs 4 K-blocks per int32)")
    dev = gu.device
    gu_c = gu if gu.is_contiguous() else gu.contiguous()
    M = gu_c.size(0) if ndim == 2 else (gu_c.numel() // two_inter)
    if M > 0 and (gu_c.data_ptr() & 7):
        require_bf16_vector_aligned(gu_c, M, two_inter, 8, "fish_scales_ops::silu_chunk_mul_quantize_1x32", "gu")
    sm_maj, flat_cap, stride_cap, pdl = _quant_fast_ctx(dev, "fish_scales_ops::silu_chunk_mul_quantize_1x32")

    k_blocks_out = inter >> 7
    out_shape = (M, inter) if ndim == 2 else (*gu.shape[:-1], inter)
    x_q = torch.empty(out_shape, dtype=torch.float8_e4m3fn, device=dev)

    if sm_maj == 10:
        m_pad = (M + 127) & ~127
        packed = torch.empty((m_pad * k_blocks_out,), dtype=torch.int32, device=dev)
        if M > 0:
            if use_ue8m0 and (gu_c.data_ptr() & 15) == 0 and (x_q.data_ptr() & 15) == 0:
                grid_x = ((m_pad * k_blocks_out * 8) + 255) >> 8
                with device_guard(dev):
                    _cached_kernel("silu_chunk_mul_quantize_1x32_wide_sm100")(
                        gu_c.view(-1).view(torch.uint32),
                        x_q.view(-1).view(torch.uint32),
                        packed,
                        M,
                        inter,
                        m_pad,
                        1 if use_ue8m0 else 0,
                        grid_x,
                        pdl,
                    )
            else:
                require_bf16_vector_aligned(gu_c, M, two_inter, 8, "fish_scales_ops::silu_chunk_mul_quantize_1x32", "gu")
                iters = 2 if ((k_blocks_out & 1) == 0) else 1
                grid_x = _fast_grid(m_pad * (k_blocks_out // iters), flat_cap, stride_cap)
                with device_guard(dev):
                    _cached_kernel("silu_chunk_mul_quantize_1x32_narrow_sm100")(
                        gu_c.view(-1).view(torch.int64),
                        x_q.view(-1).view(torch.int32),
                        packed,
                        M,
                        inter,
                        m_pad,
                        1 if use_ue8m0 else 0,
                        iters,
                        grid_x,
                        pdl,
                    )
        return x_q, packed

    m_pad = (M + 3) & ~3
    packed_km = torch.empty((k_blocks_out, m_pad), dtype=torch.int32, device=dev)

    if M > 0:
        iters = 2 if ((k_blocks_out & 1) == 0) else 1
        grid_x = _fast_grid(m_pad * (k_blocks_out // iters), flat_cap, stride_cap)
        with device_guard(dev):
            _cached_kernel("silu_chunk_mul_quantize_1x32_sm120")(
                gu_c.view(-1).view(torch.int64),
                x_q.view(-1).view(torch.int32),
                packed_km.view(-1),
                M,
                inter,
                m_pad,
                1 if use_ue8m0 else 0,
                iters,
                grid_x,
                pdl,
            )
    return x_q, packed_km.t()


# -----------------------------------------------------------------------------
# Dense BSFP8 1x128 / 128x128 quantizers
# -----------------------------------------------------------------------------

def quantize_1x128(x: torch.Tensor, use_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    _check_cuda_bf16(x, "x", require_contig=True)
    ndim = x.dim()
    if ndim < 2:
        raise RuntimeError("x must be at least 2D")
    dev = x.device
    ctx = _require_quant_arch("fish_scales_ops::quantize_1x128", dev, (9, 10, 12))

    K = x.size(-1)
    M = x.size(0) if ndim == 2 else (x.numel() // K)
    x2 = x.view(M, K)

    k512 = (K & 511) == 0
    if ctx.sm_major == 9:
        use_sm90_lanes = (not use_ue8m0) and ((K & 127) == 0) and ((x2.data_ptr() & 15) == 0)
        vec_bytes = 16 if use_sm90_lanes else (8 if k512 else 4)
        require_bf16_vector_aligned(x2, M, K, vec_bytes, "fish_scales_ops::quantize_1x128", "x")
        m_pad = (M + 3) & ~3
        k_blocks = (K + 127) >> 7
        scales = torch.empty((m_pad, k_blocks), dtype=torch.float32, device=dev)
        if M == 0:
            return torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=dev), scales

        bf16_floor = 0 if k512 else 1
        zero_pad_rows = 1 if k512 else 0
        sm_count, flat_cap, stride_cap, pdl = _sm90_quant_fast_ctx(dev)
        x_q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
        if use_sm90_lanes and ((x_q.data_ptr() & 15) == 0):
            rows_to_run = m_pad if zero_pad_rows else M
            num_groups = rows_to_run * k_blocks
            # 1 resident wave cap (6 CTAs/SM matching 0.3.0 lanes occupancy, 32 groups/CTA)
            max_ctas = max(1, sm_count) * 6
            grid_x = max(1, min(_ceil_div(num_groups, 32), max_ctas))
            kg_mul, kg_slo, kg_shi = fast_divmod_u32_params(k_blocks)
            with device_guard(dev):
                _cached_kernel("quantize_1x128_lanes_sm90")(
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
                    pdl,
                )
            return x_q.view(x.shape), scales

        rows_to_run = m_pad if zero_pad_rows else M
        grid_x = _fast_grid(rows_to_run * k_blocks, flat_cap, stride_cap)
        with device_guard(dev):
            _cached_kernel("quantize_1x128_fallback_sm90")(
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
                pdl,
            )
        return x_q.view(x.shape), scales

    sm_maj, flat_cap, stride_cap, pdl = _quant_fast_ctx(dev, "fish_scales_ops::quantize_1x128")
    # Match 0.3.0 alignment contract: 16B for fp32 lanes when 16B aligned, 8B for K%512==0, 4B otherwise.
    vec_bytes = 8 if k512 else 4
    if M > 0 and ((x2.data_ptr() & (vec_bytes - 1)) or (M > 1 and ((K << 1) & (vec_bytes - 1)))):
        require_bf16_vector_aligned(x2, M, K, vec_bytes, "fish_scales_ops::quantize_1x128", "x")

    m_pad = (M + 3) & ~3
    k_blocks = (K + 127) >> 7
    scales = torch.empty((m_pad, k_blocks), dtype=torch.float32, device=dev)

    if M == 0:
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
    if sm_maj == 12 and (k_blocks & 1) == 0 and (x_use.data_ptr() & 15) == 0 and (x_q_pad.data_ptr() & 7) == 0:
        work_warps = rows_to_run * (k_blocks >> 1)
    else:
        work_warps = rows_to_run * k_blocks
    grid_x = _fast_grid(work_warps, flat_cap, stride_cap)
    with device_guard(dev):
        _cached_kernel(f"quantize_1x128_fp32_{_suffix(sm_maj)}")(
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
            pdl,
        )

    x_q = x_q_pad[:, :K].contiguous() if K != k_aligned else x_q_pad
    return x_q.view(x.shape), scales


def quantize_1x128_contract(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _check_cuda_bf16(x, "x", require_contig=True)
    if x.dim() != 2:
        raise ValueError(f"quantize_1x128_contract: x must be 2-D [M, K], got {x.dim()}-D")
    ctx = get_device_ctx(x.device)
    if ctx.sm_major != 9:
        raise NotImplementedError(
            "quantize_1x128_contract is the activation quantizer of the sm_90 contract (fso.dense.quantize_activation); "
            f"this device is sm_{ctx.sm_major}x, whose contract is MXFP8 1x32 (quantize_1x32_packed)"
        )
    M, K = int(x.shape[0]), int(x.shape[1])
    if K % 128 != 0:
        raise ValueError(f"quantize_1x128_contract: K must be a multiple of 128; got K={K}")
    use_lanes = (x.data_ptr() & 15) == 0
    if not use_lanes:
        require_bf16_vector_aligned(x, M, K, 4, "fish_scales_ops::quantize_1x128_contract", "x")

    m_pad = _ceil_div(M, 4) * 4
    k_blocks = K // 128
    x_q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((m_pad, k_blocks), dtype=torch.float32, device=x.device)
    if M == 0:
        return x_q, scales

    sm_count, flat_cap, stride_cap, pdl = _sm90_quant_fast_ctx(x.device)
    if use_lanes and ((x_q.data_ptr() & 15) == 0):
        num_groups = m_pad * k_blocks
        max_ctas = max(1, sm_count) * 6
        grid_x = max(1, min(_ceil_div(num_groups, 32), max_ctas))
        kg_mul, kg_slo, kg_shi = fast_divmod_u32_params(k_blocks)
        with device_guard(x.device):
            _cached_kernel("quantize_1x128_lanes_sm90")(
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
                pdl,
            )
    else:
        grid_x = _fast_grid(m_pad * k_blocks, flat_cap, stride_cap)
        with device_guard(x.device):
            _cached_kernel("quantize_1x128_fallback_sm90")(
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
                pdl,
            )
    return x_q, scales


def quantize_1x128_packed(x: torch.Tensor, use_ue8m0: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    _check_cuda_bf16(x, "x", require_contig=True)
    ndim = x.dim()
    if ndim < 2:
        raise RuntimeError("x must be at least 2D")
    K = x.size(-1)
    if K & 127:
        raise RuntimeError(f"K must be a multiple of 128 (1x128 scale blocks); got K={K}")
    dev = x.device
    M = x.size(0) if ndim == 2 else (x.numel() // K)
    vec_bytes = 8 if ((K & 511) == 0) else 4
    if M > 0 and (x.data_ptr() & (vec_bytes - 1)):
        require_bf16_vector_aligned(x, M, K, vec_bytes, "fish_scales_ops::quantize_1x128_packed", "x")
    sm_maj, flat_cap, stride_cap, pdl = _quant_fast_ctx(dev, "fish_scales_ops::quantize_1x128_packed")

    k_blocks_in = K >> 7
    k_words = (k_blocks_in + 3) >> 2
    x_q = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=dev)

    if sm_maj == 10:
        m_pad128 = (M + 127) & ~127
        packed = torch.empty((m_pad128 * k_blocks_in,), dtype=torch.int32, device=dev)
        if M > 0:
            x_use = x if ((x.data_ptr() & 7) == 0) else x.clone()
            bf16_floor = 0 if ((K & 511) == 0) else 1
            grid_x = _fast_grid(m_pad128 * k_words, flat_cap, stride_cap)
            with device_guard(dev):
                _cached_kernel("quantize_1x128_packed_sm100")(
                    x_use.view(-1).view(torch.int64),
                    x_q.view(-1).view(torch.int32),
                    packed,
                    M,
                    K,
                    m_pad128,
                    1 if use_ue8m0 else 0,
                    bf16_floor,
                    grid_x,
                    pdl,
                )
        return x_q, packed

    m_pad = (M + 3) & ~3
    packed = torch.empty((m_pad, k_words), dtype=torch.int32, device=dev)

    if M > 0:
        x_use = x if ((x.data_ptr() & 7) == 0) else x.clone()
        bf16_floor = 0 if ((K & 511) == 0) else 1
        grid_x = _fast_grid(m_pad * k_words, flat_cap, stride_cap)
        with device_guard(dev):
            _cached_kernel("quantize_1x128_packed_sm120")(
                x_use.view(-1).view(torch.int64),
                x_q.view(-1).view(torch.int32),
                packed.view(-1),
                M,
                K,
                m_pad,
                1 if use_ue8m0 else 0,
                bf16_floor,
                grid_x,
                pdl,
            )
    return x_q, packed


def quantize_128x128(w: torch.Tensor, use_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    _check_cuda_bf16(w, "w", require_contig=True)
    if w.dim() != 2:
        raise RuntimeError("w must be 2D")
    ctx = _require_quant_arch("fish_scales_ops::quantize_128x128", w.device, (9, 10, 12))

    N, K = int(w.shape[0]), int(w.shape[1])
    n_blocks = _ceil_div(N, 128)
    k_blocks = _ceil_div(K, 128)
    w_q = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=w.device)
    scales = torch.empty((n_blocks, k_blocks), dtype=torch.float32, device=w.device)

    if N > 0 and K > 0:
        total_tiles = n_blocks * k_blocks
        grid_x = min(total_tiles, max(1, ctx.sm_count) * 16)
        with device_guard(w.device):
            _cached_kernel(f"quantize_128x128_{_suffix(ctx.sm_major)}")(
                w.view(-1).view(torch.uint16),
                w_q.view(-1).view(torch.uint8),
                scales.view(-1),
                N,
                K,
                1 if use_ue8m0 else 0,
                grid_x,
            )
    return w_q, scales


# -----------------------------------------------------------------------------
# Scale repacks
# -----------------------------------------------------------------------------

def repack_mxfp8_scales(scales_f32: torch.Tensor) -> torch.Tensor:
    if not (scales_f32.is_cuda and scales_f32.dtype == torch.float32):
        raise RuntimeError("scales must be CUDA fp32")
    if scales_f32.dim() != 2:
        raise RuntimeError("scales must be 2D [pad(M,4), K/32]")
    ctx = _require_blackwell_quant("fish_scales_ops::repack_mxfp8_scales", scales_f32.device)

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
        grid_x = min(_ceil_div(total, 256), max(1, ctx.sm_count) * 24)
        with device_guard(scales_f32.device):
            _cached_kernel(f"repack_ue8m0_per_row_{_suffix(ctx.sm_major)}")(
                packed.t().reshape(-1),
                scales_f32.contiguous().reshape(-1),
                m_pad,
                k_blocks_in,
                k_blocks_out,
                grid_x,
            )
    return packed


def repack_fp8_act_scales(sx_f32: torch.Tensor, check: bool = True) -> torch.Tensor:
    if not (sx_f32.is_cuda and sx_f32.dtype == torch.float32):
        raise RuntimeError("sx_f32 must be CUDA fp32 (output of quantize_1x128(use_ue8m0=True))")
    if sx_f32.dim() != 2:
        raise RuntimeError("sx_f32 must be 2D [pad(M,4), K/128]")
    ctx = _require_blackwell_quant("fish_scales_ops::repack_fp8_act_scales", sx_f32.device)

    m_pad = int(sx_f32.shape[0])
    k_blocks_in = int(sx_f32.shape[1])
    if m_pad % 4 != 0:
        raise RuntimeError("sx_f32.size(0) must be a multiple of 4")
    if check:
        _check_scales_are_ue8m0(sx_f32, "repack_fp8_act_scales: activation scales")

    if ctx.sm_major == 10:
        m_pad128 = _ceil_div(m_pad, 128) * 128
        packed = torch.empty((m_pad128 * k_blocks_in,), dtype=torch.int32, device=sx_f32.device)
        if m_pad128 > 0 and k_blocks_in > 0:
            total = m_pad128 * k_blocks_in
            grid_x = min(_ceil_div(total, 256), max(1, ctx.sm_count) * 24)
            fn = _cached_kernel("repack_ue8m0_1x128_atom_sm100")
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

    k_blocks_out = _ceil_div(k_blocks_in, 4)
    packed = torch.empty((m_pad, k_blocks_out), dtype=torch.int32, device=sx_f32.device)
    if m_pad > 0 and k_blocks_out > 0:
        total = m_pad * k_blocks_out
        grid_x = min(_ceil_div(total, 256), max(1, ctx.sm_count) * 24)
        with device_guard(sx_f32.device):
            _cached_kernel("repack_ue8m0_per_row_sm120")(
                packed.reshape(-1),
                sx_f32.contiguous().reshape(-1),
                m_pad,
                k_blocks_in,
                k_blocks_out,
                grid_x,
            )
    return packed


def repack_fp8_wgt_scales(sw_f32: torch.Tensor, check: bool = True) -> torch.Tensor:
    if not (sw_f32.is_cuda and sw_f32.dtype == torch.float32):
        raise RuntimeError("sw_f32 must be CUDA fp32 (output of quantize_128x128)")
    if sw_f32.dim() != 2:
        raise RuntimeError("sw_f32 must be 2D [N/128, K/128]")
    ctx = _require_blackwell_quant("fish_scales_ops::repack_fp8_wgt_scales", sw_f32.device)

    n_blocks_in = int(sw_f32.shape[0])
    k_blocks_in = int(sw_f32.shape[1])
    if check:
        _check_scales_are_ue8m0(sw_f32, "repack_fp8_wgt_scales: weight scales")

    n = n_blocks_in * 128
    if ctx.sm_major == 10:
        packed = torch.empty((n * k_blocks_in,), dtype=torch.int32, device=sw_f32.device)
        if n > 0 and k_blocks_in > 0:
            total = n * k_blocks_in
            grid_x = min(_ceil_div(total, 256), max(1, ctx.sm_count) * 24)
            fn = _cached_kernel("repack_ue8m0_128x128_atom_sm100")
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

    n_pad = _ceil_div(n, 4) * 4
    k_blocks_out = _ceil_div(k_blocks_in, 4)
    packed = torch.empty((n_pad, k_blocks_out), dtype=torch.int32, device=sw_f32.device)
    if n_pad > 0 and k_blocks_out > 0:
        total = n_pad * k_blocks_out
        grid_x = min(_ceil_div(total, 256), max(1, ctx.sm_count) * 24)
        with device_guard(sw_f32.device):
            _cached_kernel("repack_ue8m0_expand_n_sm120")(
                packed.reshape(-1),
                sw_f32.contiguous().reshape(-1),
                n_pad,
                n_blocks_in,
                k_blocks_in,
                k_blocks_out,
                grid_x,
            )
    return packed


# -----------------------------------------------------------------------------
# Grouped MXFP8 1x32 quantizers (MoE masked + compact)
# -----------------------------------------------------------------------------

def _run_grouped_gather(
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
    ctx = _require_blackwell_quant(op_name, dev)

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

    if n_pairs == 0:
        return

    sm_maj, flat_cap, stride_cap, pdl = _quant_fast_ctx(dev, op_name)
    num_kp = K >> 7
    if (
        sm_maj == 10
        and use_ue8m0
        and (x.data_ptr() & 15) == 0
        and (x_q.data_ptr() & 15) == 0
    ):
        scatter_mode = quant_gather_scatter_mode(M, topk, num_kp, ctx, warps_per_cta=32)
        work_groups = (M * num_kp) if scatter_mode else (n_pairs * num_kp)
        ctas = max(1, (work_groups + 15) >> 4)
        grid_x = min(ctas, max(1, ctx.sm_count) * 32)
        fn = _cached_kernel("quantize_1x32_grouped_gather_wide_sm100")
        with device_guard(dev):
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
                pdl,
            )
        return

    iters = 2 if ((num_kp & 1) == 0) else 1
    k_groups = num_kp // iters
    scatter_mode = quant_gather_scatter_mode(M, topk, k_groups, ctx)
    work_warps = (M * k_groups) if scatter_mode else (n_pairs * k_groups)
    grid_x = _fast_grid(work_warps, flat_cap, stride_cap)

    with device_guard(dev):
        _cached_kernel(f"quantize_1x32_grouped_gather_{_suffix(sm_maj)}")(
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
            pdl,
        )


def quantize_1x32_grouped_gather(
    x: torch.Tensor,
    slot_of_flat: torch.Tensor,
    topk: int,
    num_groups: int,
    m_cap: int,
    use_ue8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    op_name = "fish_scales_ops::quantize_1x32_grouped_gather"
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()):
        raise RuntimeError("x must be contiguous CUDA bf16")
    if x.dim() != 2:
        raise RuntimeError("x must be 2D [M, K]")
    if not (slot_of_flat.is_cuda and slot_of_flat.dtype == torch.int32 and slot_of_flat.is_contiguous()):
        raise RuntimeError("slot_of_flat must be contiguous CUDA int32")
    if slot_of_flat.device != x.device:
        raise RuntimeError(f"{op_name}: every tensor must be on {x.device}")
    ctx = _require_blackwell_quant(op_name, x.device)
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
    kp = K // 128
    x_q = torch.empty((num_groups, m_cap, K), dtype=torch.float8_e4m3fn, device=x.device)
    if ctx.sm_major == 10:
        m_cap_pad128 = _ceil_div(m_cap, 128) * 128
        packed = torch.zeros((num_groups, m_cap_pad128 * kp), dtype=torch.int32, device=x.device)
    else:
        packed = torch.empty((num_groups, kp, m_cap), dtype=torch.int32, device=x.device)
    _run_grouped_gather(
        x, slot_of_flat, topk, num_groups, m_cap, use_ue8m0, x_q, packed,
        op_name,
    )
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
    if not (x_q.is_cuda and x_q.dtype == torch.float8_e4m3fn and x_q.is_contiguous()):
        raise RuntimeError("x_q must be contiguous CUDA float8_e4m3fn")
    if not (packed.is_cuda and packed.dtype == torch.int32 and packed.is_contiguous()):
        raise RuntimeError("packed must be contiguous CUDA int32")
    _run_grouped_gather(
        x, slot_of_flat, topk, num_groups, m_cap, use_ue8m0, x_q, packed,
        "fish_scales_ops::quantize_1x32_grouped_gather_out",
    )


def _run_silu_grouped(
    gu: torch.Tensor,
    slot_of_flat: torch.Tensor,
    use_ue8m0: bool,
    pairwise: bool,
    dq: torch.Tensor,
    sd: torch.Tensor,
    op_name: str,
) -> None:
    if not (gu.is_cuda and gu.dtype == torch.bfloat16 and gu.is_contiguous()):
        raise RuntimeError("gu must be contiguous CUDA bf16")
    if gu.dim() not in (2, 3):
        raise RuntimeError("gu must be 2D [R, 2*INTER] or 3D [G, m_cap, 2*INTER]")
    if not (slot_of_flat.is_cuda and slot_of_flat.dtype == torch.int32 and slot_of_flat.is_contiguous()):
        raise RuntimeError("slot_of_flat must be contiguous CUDA int32")
    dev = gu.device
    if slot_of_flat.device != dev or dq.device != dev or sd.device != dev:
        raise RuntimeError(f"{op_name}: every tensor must be on {dev}")
    ctx = _require_blackwell_quant(op_name, dev)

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
    if n_pairs > 0:
        require_bf16_vector_aligned(gu, G * m_cap, two_inter, 16 if pairwise else 8, op_name, "gu")
        require_out_aligned(dq, G * m_cap, inter, 4, op_name, "dq")

    if n_pairs == 0:
        return

    sm_maj, flat_cap, stride_cap, pdl = _quant_fast_ctx(dev, op_name)
    num_kp = inter >> 7
    iters = 2 if ((num_kp & 1) == 0) else 1
    k_groups = num_kp // iters
    grid_x = _fast_grid(n_pairs * k_groups, flat_cap, stride_cap)

    with device_guard(dev):
        _cached_kernel(f"silu_chunk_mul_quantize_1x32_grouped_{_suffix(sm_maj)}")(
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
            pdl,
        )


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
    ctx = _require_blackwell_quant(op_name, gu.device)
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
    kp = inter // 128
    dq = torch.empty((G, m_cap, inter), dtype=torch.float8_e4m3fn, device=gu.device)
    if ctx.sm_major == 10:
        m_cap_pad128 = _ceil_div(m_cap, 128) * 128
        sd = torch.zeros((G, m_cap_pad128 * kp), dtype=torch.int32, device=gu.device)
    else:
        sd = torch.empty((G, kp, m_cap), dtype=torch.int32, device=gu.device)
    _run_silu_grouped(
        gu, slot_of_flat, use_ue8m0, pairwise, dq, sd,
        op_name,
    )
    return dq, sd


def silu_chunk_mul_quantize_1x32_grouped_out(
    gu: torch.Tensor,
    slot_of_flat: torch.Tensor,
    use_ue8m0: bool,
    pairwise: bool,
    dq: torch.Tensor,
    sd: torch.Tensor,
) -> None:
    if not (dq.is_cuda and dq.dtype == torch.float8_e4m3fn and dq.is_contiguous()):
        raise RuntimeError("dq must be contiguous CUDA float8_e4m3fn")
    if not (sd.is_cuda and sd.dtype == torch.int32 and sd.is_contiguous()):
        raise RuntimeError("sd must be contiguous CUDA int32")
    _run_silu_grouped(
        gu, slot_of_flat, use_ue8m0, pairwise, dq, sd,
        "fish_scales_ops::silu_chunk_mul_quantize_1x32_grouped_out",
    )


# -----------------------------------------------------------------------------
# sm_90 MoE 1x128 quant ops (masked grouped + contiguous sorted)
# -----------------------------------------------------------------------------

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
    dev = x.device
    if slot_of_flat.device != dev:
        raise RuntimeError(f"{op}: slot_of_flat must be on {dev}")
    ctx = get_device_ctx(dev)
    if ctx.sm_major != 9:
        raise NotImplementedError("quantize_1x128_grouped_gather_sm90 is the sm_90 (H200) grouped path only")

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
    if n_pairs > 0 and tk > 0:
        _, flat_cap, stride_cap, pdl = _sm90_quant_fast_ctx(dev)
        grid_x = _fast_grid(n_pairs * kb, flat_cap, stride_cap)
        kb_mul, kb_slo, kb_shi = fast_divmod_u32_params(kb)
        tk_mul, tk_slo, tk_shi = fast_divmod_u32_params(tk)
        mc_mul, mc_slo, mc_shi = fast_divmod_u32_params(mc)
        with device_guard(dev):
            _cached_kernel("quantize_1x128_grouped_gather_sm90")(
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
                pdl,
            )
    return x_q, sfa


def quantize_1x128_sorted_gather_sm90(
    x: torch.Tensor,
    flat_to_sorted: torch.Tensor,
    p_max: int,
    topk: int,
    x_q: torch.Tensor | None = None,
    sa: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw 1x128 sorted gather op (native sm_90 pair/token kernels; alignment-checked fallback on sm_120)."""
    op = "fish_scales_ops::quantize_1x128_sorted_gather_sm90"
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()):
        raise RuntimeError("x must be contiguous CUDA bf16 [M, K]")
    if not (flat_to_sorted.is_cuda and flat_to_sorted.dtype == torch.int32 and flat_to_sorted.is_contiguous()):
        raise RuntimeError("flat_to_sorted must be contiguous CUDA int32")
    dev = x.device
    if flat_to_sorted.device != dev:
        raise RuntimeError(f"{op}: flat_to_sorted must be on {dev}")
    ctx = _require_quant_arch(op, dev, (9, 10, 12))

    M, K = int(x.shape[0]), int(x.shape[1])
    P_max = int(p_max)
    tk = int(topk)
    R = int(flat_to_sorted.numel())
    if K % 128 != 0:
        raise RuntimeError("K must be a multiple of 128")
    Kb = K // 128
    sfa_ld = _ceil_div(P_max, 4) * 4

    if R > 0 and tk > 0:
        n_tokens = _ceil_div(R, tk)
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

    if R <= 0 or tk <= 0 or M <= 0 or P_max <= 0:
        return xq_out, sa_out

    if ctx.sm_major == 9:
        sm_count, flat_cap, stride_cap, pdl = _sm90_quant_fast_ctx(dev)
        if n_tokens < 32:
            grid_x = _fast_grid(R * Kb, flat_cap, stride_cap)
            kb_mul, kb_slo, kb_shi = fast_divmod_u32_params(Kb)
            tk_mul, tk_slo, tk_shi = fast_divmod_u32_params(tk)
            with device_guard(dev):
                _cached_kernel("quantize_1x128_sorted_gather_pair_sm90")(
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
                    pdl,
                )
        else:
            target_warps = 2048
            n_steps = _ceil_div(K, 256)
            log2_chunks = 0
            while (1 << log2_chunks) < n_steps and (n_tokens << log2_chunks) < target_warps:
                log2_chunks += 1
            steps_per_chunk = _ceil_div(n_steps, 1 << log2_chunks)
            log2_groups = 0
            while (1 << log2_groups) < tk and (n_tokens << (log2_chunks + log2_groups)) < target_warps:
                log2_groups += 1
            pairs_per_group = _ceil_div(tk, 1 << log2_groups)
            n_items = n_tokens << (log2_chunks + log2_groups)
            vec16 = 1 if (x.data_ptr() & 15) == 0 else 0
            # 128-thread CTAs (4 warps/CTA, up to 16 resident CTAs/SM on Hopper)
            ctas = _ceil_div(n_items, 4)
            wave128 = max(1, sm_count) * 16
            grid_x = ctas if ctas <= wave128 * 16 else min(ctas, wave128 * 4)
            with device_guard(dev):
                _cached_kernel("quantize_1x128_sorted_gather_token_sm90")(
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
                    pdl,
                )
        return xq_out, sa_out

    with device_guard(dev):
        tok_q, tok_s = quantize_1x128(x, use_ue8m0=False)
        dst = flat_to_sorted.reshape(-1).to(torch.int64)
        tok_idx = torch.arange(R, device=dev, dtype=torch.int64) // tk
        valid = (dst >= 0) & (dst < P_max) & (tok_idx < M)
        dst_v = dst[valid]
        tok_v = tok_idx[valid]
        if dst_v.numel() > 0:
            xq_out.view(torch.uint8).index_copy_(0, dst_v, tok_q.view(torch.uint8).index_select(0, tok_v))
            sa_out.index_copy_(1, dst_v, tok_s[:M].index_select(0, tok_v).t())
    return xq_out, sa_out


def silu_chunk_mul_quantize_1x128_grouped_sm90(
    gu: torch.Tensor,
    slot_of_flat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    op = "fish_scales_ops::silu_chunk_mul_quantize_1x128_grouped_sm90"
    if not (gu.is_cuda and gu.dtype == torch.bfloat16 and gu.dim() == 3 and gu.is_contiguous()):
        raise RuntimeError("gu must be contiguous CUDA bf16 [G, m_cap, 2*INTER]")
    if not (slot_of_flat.is_cuda and slot_of_flat.dtype == torch.int32 and slot_of_flat.is_contiguous()):
        raise RuntimeError("slot_of_flat must be contiguous CUDA int32")
    dev = gu.device
    if slot_of_flat.device != dev:
        raise RuntimeError(f"{op}: slot_of_flat must be on {dev}")
    ctx = get_device_ctx(dev)
    if ctx.sm_major != 9:
        raise NotImplementedError("silu_chunk_mul_quantize_1x128_grouped_sm90 is the sm_90 (H200) grouped path only")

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
    if n_pairs > 0:
        _, flat_cap, stride_cap, pdl = _sm90_quant_fast_ctx(dev)
        grid_x = _fast_grid(n_pairs * kb, flat_cap, stride_cap)
        kb_mul, kb_slo, kb_shi = fast_divmod_u32_params(kb)
        mc_mul, mc_slo, mc_shi = fast_divmod_u32_params(mc)
        with device_guard(dev):
            _cached_kernel("silu_chunk_mul_quantize_1x128_grouped_sm90")(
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
                pdl,
            )
    return x_q, sfa


def silu_chunk_mul_quantize_1x128_sorted_sm90(
    gu: torch.Tensor,
    flat_to_sorted: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    op = "fish_scales_ops::silu_chunk_mul_quantize_1x128_sorted_sm90"
    if not (gu.is_cuda and gu.dtype == torch.bfloat16 and gu.dim() == 2 and gu.is_contiguous()):
        raise RuntimeError("gu must be contiguous CUDA bf16 [P_max, 2*INTER]")
    if not (flat_to_sorted.is_cuda and flat_to_sorted.dtype == torch.int32 and flat_to_sorted.is_contiguous()):
        raise RuntimeError("flat_to_sorted must be contiguous CUDA int32")
    dev = gu.device
    if flat_to_sorted.device != dev:
        raise RuntimeError(f"{op}: flat_to_sorted must be on {dev}")
    ctx = get_device_ctx(dev)
    if ctx.sm_major != 9:
        raise NotImplementedError("silu_chunk_mul_quantize_1x128_sorted_sm90 is the sm_90 (H200) grouped path only")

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
    sfa_ld = _ceil_div(P_max, 4) * 4
    x_q = torch.empty((P_max, inter), dtype=torch.float8_e4m3fn, device=dev)
    sfa = torch.empty((kb, sfa_ld), dtype=torch.float32, device=dev)
    if R > 0:
        _, flat_cap, stride_cap, pdl = _sm90_quant_fast_ctx(dev)
        grid_x = _fast_grid(R * kb, flat_cap, stride_cap)
        kb_mul, kb_slo, kb_shi = fast_divmod_u32_params(kb)
        with device_guard(dev):
            _cached_kernel("silu_chunk_mul_quantize_1x128_sorted_sm90")(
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
                pdl,
            )
    return x_q, sfa
