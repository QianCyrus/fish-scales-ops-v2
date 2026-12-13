"""SM100/SM103 (B200 / B300) CuTe-DSL AOT Dense MXFP8 / MXFP4A8 & Quantized-Out launcher."""
from __future__ import annotations

import math
import re
from typing import Optional

import torch

from ..._core.buffers import dummy_bf16_1d, dummy_bf16_2d
from ..._core.config import get_config, log_stderr
from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.loader import get_kernel, get_tuning_table
from ..._core.plan import (
    ZERO_WORKSPACE,
    LaunchPlan,
    arch_tag,
    cached_planner,
    epilogue_label,
)
from .._align import require_bf16_vector_aligned
from ..quant import (
    quantize_1x32_packed,
    quantize_1x128_packed,
    quantize_128x128,
    repack_fp8_act_scales,
    repack_fp8_wgt_scales,
)
from .base import DenseBase, dense_pdl_flag, raw_flat_i32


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


def _prepare_sm100_weight_scale(sw: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return ``(scale_for_launch, weights_ready)`` for an int32 SM100 weight scale.

    Contiguous tensors and 2-D N-fastest views are consumed zero-copy by ``raw_flat_i32``
    (``weights_ready=True``). A 1-D strided view has no transpose ambiguity, so copy it
    contiguously and mark ``weights_ready=False`` to suppress pre-wait PDL TMA weight prefetch.
    Non-canonical multi-dimensional views are rejected by ``raw_flat_i32``.
    """
    if sw.is_contiguous() or (sw.dim() == 2 and sw.t().is_contiguous()):
        return sw, True
    if sw.dim() == 1:
        return sw.contiguous(), False
    raw_flat_i32(sw)  # raises ValueError for non-canonical multi-dim scale views
    return sw, True


def _sm100_clc_clusters(
    M: int, N: int, tm: int, tn: int, cm: int, cn: int, sw: int, raster_along_m: bool = True
) -> int:
    """Upper bound on CLC gridDim.z clusters (must be <= 65535 for CUDA launch)."""
    m_ctas = (M + tm - 1) // tm
    n_ctas = (N + tn - 1) // tn
    m_cl = (m_ctas + cm - 1) // cm
    n_cl = (n_ctas + cn - 1) // cn
    if sw > 1:
        if raster_along_m:
            n_cl = ((n_cl + sw - 1) // sw) * sw
        else:
            m_cl = ((m_cl + sw - 1) // sw) * sw
    return m_cl * n_cl


_NO_RES_PEAK_MAP: dict[str, str] = {
    "sm100_peak_128x64_c1x1_epi": "sm100_peak_128x64_c1x1_bias",
    "sm100_peak_256x64_c2x1_epi": "sm100_peak_256x64_c2x1_bias",
    "sm100_peak_128x128_c1x1_epi": "sm100_peak_128x128_c1x1_bias",
    "sm100_peak_128x192_c1x1_epi": "sm100_peak_128x192_c1x1_bias",
    "sm100_peak_256x128_c2x1_st_epi": "sm100_peak_256x128_c2x1_st_bias",
    "sm100_peak_256x192_c2x1_epi": "sm100_peak_256x192_c2x1_bias",
}

_NO_ACT_SK_MAP: dict[str, str] = {
    "sm100_sk_128x64_s2_epi": "sm100_sk_128x64_s2_biasres",
    "sm100_sk_128x64_s4_epi": "sm100_sk_128x64_s4_biasres",
}


def _sm100_pick_dense_kernel_base(
    M: int,
    N: int,
    K: int,
    has_epi: bool,
    ctx: DeviceContext,
    *,
    has_res: bool = False,
    act_code: int = 0,
    weights_ready: bool = True,
) -> tuple[str, str, int]:
    """Select empirically optimal B300 CuTe-DSL AOT dense kernel (rule cascade; identity calls are then
    post-processed by _sm100_identity_route_fixes, see _sm100_pick_dense_kernel).

    Returns (kernel_name, kind, extra) where:
      - kind == 'sk': Swap-AB in-cluster DSMEM Split-K (extra = wf_stages)
      - kind == 'sp': Swap-AB persistent (extra = wf_stages)
      - kind == 'peak': Non-swap-AB Peak-MFU (extra = max_active_clusters)
    """
    sm_count = max(1, ctx.sm_count)
    mac_1x1 = sm_count
    mac_2x1 = max(1, sm_count // 2)
    # B300 8-GPC topology fits 33 active 4x1 clusters (132 SMs), 32 uniform 2x2 clusters (4/GPC * 8 = 128 SMs),
    # and 16 active 8-CTA 2x4 clusters (2/GPC * 8 = 128 SMs).
    mac_4x1 = 33 if sm_count == 148 else max(1, sm_count // 4)
    mac_2x2 = 32 if sm_count == 148 else max(1, sm_count // 4)
    mac_2x4_clc = 16 if sm_count == 148 else max(1, sm_count // 8)
    suf = "_epi" if has_epi else "_id"

    def _spec_epi(kname: str, kind: str, extra: int) -> tuple[str, str, int]:
        if has_epi and not has_res:
            mapped = _NO_RES_PEAK_MAP.get(kname)
            if mapped is not None:
                return mapped, kind, extra
        return kname, kind, extra

    def _spec_sk(kname: str, extra: int) -> tuple[str, str, int]:
        if has_epi and act_code == 0:
            mapped = _NO_ACT_SK_MAP.get(kname)
            if mapped is not None:
                return mapped, "sk", extra
        return kname, "sk", extra

    # Non-128-multiple N (e.g. linear_fp8 with N=64) -> non-swap-AB 1-SM 128x64
    if N % 128 != 0:
        return _spec_epi(f"sm100_peak_128x64_c1x1{suf}", "peak", mac_1x1)

    tuning = get_tuning_table(10)
    sm_cfg = tuning["families"]["dense_smallm"]
    pdl = dense_pdl_flag(sm_cfg)
    decode_m_max = int(tuning["host_family_select"].get("smallm_m_max", 128))
    wf_1 = 4 if (pdl and weights_ready) else 0

    tiles_n = N // 128
    k_blks = K // 128
    wf_sp = wf_1 if k_blks >= 5 else (min(wf_1, 2) if k_blks >= 4 else 0)
    wf_s2 = wf_1 if k_blks >= 10 else (min(wf_1, 2) if k_blks >= 8 else 0)
    wf_s4 = wf_1 if k_blks >= 20 else (min(wf_1, 2) if k_blks >= 16 else 0)
    wf_2 = (2 if k_blks >= 8 else 1) if (pdl and weights_ready and k_blks >= 5) else 0

    # Tier 0: Decode & narrow-N Swap-AB band (M <= 128)
    if M <= decode_m_max:
        if M <= 8:
            if tiles_n * 4 <= sm_count and k_blks >= 16:
                return f"sm100_sk_128x8_s4{suf}", "sk", wf_s4
            if tiles_n * 2 <= sm_count and k_blks >= 8:
                return f"sm100_sk_128x8_s2{suf}", "sk", wf_s2
            return f"sm100_sp_128x8{suf}", "sp", wf_sp
        if M <= 16:
            if tiles_n * 4 <= sm_count and k_blks >= 32:
                return f"sm100_sk_128x16_s4{suf}", "sk", wf_s4
            if tiles_n * 2 <= sm_count and k_blks >= 10:
                return f"sm100_sk_128x16_s2{suf}", "sk", wf_s2
            return f"sm100_sp_128x16{suf}", "sp", wf_sp
        if M <= 32:
            if tiles_n * 4 <= sm_count and k_blks >= 32:
                return f"sm100_sk_128x32_s4{suf}", "sk", wf_s4
            if tiles_n * 2 <= sm_count and k_blks >= 16:
                return f"sm100_sk_128x32_s2{suf}", "sk", wf_s2
            return f"sm100_sp_128x32{suf}", "sp", wf_sp
        if M <= 64:
            if tiles_n * 4 <= sm_count and k_blks >= 40:
                return _spec_sk(f"sm100_sk_128x64_s4{suf}", wf_s4)
            if tiles_n * 2 <= sm_count and (k_blks >= 32 or (k_blks >= 16 and tiles_n <= 24)):
                return _spec_sk(f"sm100_sk_128x64_s2{suf}", wf_s2)
            if N % 256 == 0 and k_blks > 8 and (N // 256) * 2 <= sm_count:
                return f"sm100_sp_256x64_c2x1{suf}", "sp", wf_2
            if tiles_n <= sm_count:
                return f"sm100_sp_128x64{suf}", "sp", wf_sp
        else:
            if tiles_n * 8 <= sm_count and k_blks >= 40:
                return _spec_sk(f"sm100_sk_128x64_s4{suf}", wf_s4)
            if tiles_n * 4 <= sm_count and (k_blks >= 16 or (k_blks >= 8 and tiles_n * 4 <= 80)):
                return _spec_sk(f"sm100_sk_128x64_s2{suf}", wf_s2)

    # Tier 0b: Mid-M narrow-N DSMEM Split-K & 2-SM Swap-AB Persistent
    m_tiles64 = (M + 63) // 64
    if decode_m_max < M <= 384 and tiles_n <= 24:
        min_kb_s2 = 10 if tiles_n <= 12 else 16
        if m_tiles64 * tiles_n * 4 <= sm_count and k_blks >= 40:
            return _spec_sk(f"sm100_sk_128x64_s4{suf}", wf_s4)
        if m_tiles64 * tiles_n * 2 <= sm_count and k_blks >= min_kb_s2:
            return _spec_sk(f"sm100_sk_128x64_s2{suf}", wf_s2)

    ctas_256x64 = ((M + 255) // 256) * ((N + 63) // 64) * 2
    # 128 < M <= 192 wide-N short-K 1-wave Swap-AB Persistent (e.g. wqkv/fc1 N=5120/6144 -> 120..144 SMs in 1 wave)
    if 128 < M <= 192 and K <= 2560 and ctas_256x64 > sm_count and m_tiles64 * tiles_n <= sm_count:
        if N % 256 == 0:
            return f"sm100_sp_256x64_c2x1{suf}", "sp", wf_2
        return f"sm100_sp_128x64{suf}", "sp", wf_sp

    # Mid-M narrow-N long-K 2-SM Swap-AB Persistent (Audio fc2/conv_out M=533/1079 N=1280, LLM wo/o M=288..576 N=2048)
    # When a row-major residual is fused and 1-wave non-swap 256x64 fits, PeakGemm uses coalesced cp.async residual loads.
    if 256 < M <= 640 and N % 256 == 0 and N <= 2048 and K >= 4096:
        if has_res and ctas_256x64 <= sm_count:
            return "sm100_peak_256x64_c2x1_epi", "peak", mac_2x1
        if (N // 256) * m_tiles64 * 2 <= sm_count:
            return f"sm100_sp_256x64_c2x1{suf}", "sp", wf_2
    if 640 < M <= 896 and N % 256 == 0 and N <= 1280 and K >= 4096:
        m_tiles128 = (M + 127) // 128
        if (N // 256) * m_tiles128 * 2 <= sm_count:
            return f"sm100_sp_256x128_c2x1{suf}", "sp", wf_2

    # Precompute 1-Wave non-swap-AB CTA counts
    ctas_128x64 = ((M + 127) // 128) * ((N + 63) // 64)
    ctas_256x128 = ((M + 255) // 256) * ((N + 127) // 128) * 2
    ctas_128x128 = ((M + 127) // 128) * ((N + 127) // 128)
    ctas_256x192 = ((M + 255) // 256) * ((N + 191) // 192) * 2
    ctas_128x192 = ((M + 127) // 128) * ((N + 191) // 192)
    ctas_128x256 = ((M + 127) // 128) * ((N + 255) // 256)
    ctas_256x256 = ((M + 255) // 256) * ((N + 255) // 256) * 2

    # Ultra-short K (K <= 512, e.g. shared_down K=512 = 4 K-blocks): 1-SM avoids 2-SM cluster sync latency
    if not has_epi and K <= 512 and M > 128:
        if M <= 256 and m_tiles64 * tiles_n <= sm_count:
            return "sm100_sp_128x64_id", "sp", wf_sp
        if ctas_128x64 <= sm_count:
            return "sm100_peak_128x64_c1x1_id", "peak", mac_1x1
        return "sm100_peak_128x128_c1x1_id", "peak", mac_1x1

    # Narrow-N large-M 4-CTA B-multicast when N % 256 != 0 (e.g. N=1152/1536, 512x128 cluster tile)
    if not has_epi and M >= 4096 and M % 512 == 0 and N <= 1536 and N % 256 != 0 and K >= 1024:
        cl_4x1 = (M // 512) * (N // 128)
        cl_2x1 = (M // 256) * (N // 128)
        eff_4x1 = (cl_4x1 / math.ceil(cl_4x1 / mac_4x1)) * 4.0
        eff_2x1 = (cl_2x1 / math.ceil(cl_2x1 / mac_2x1)) * 2.0
        if eff_4x1 >= eff_2x1 * 0.95:
            return "sm100_peak_256x128_c4x1_st_id", "peak", mac_4x1

    # Tier 1: 1-Wave Optimal Non-Swap-AB Selection (fill SMs in a single wave with minimal cold weight traffic)
    if M > 128 and ctas_256x64 <= sm_count // 2:
        return _spec_epi(f"sm100_peak_256x64_c2x1{suf}", "peak", mac_2x1)
    if ctas_128x64 <= sm_count:
        return _spec_epi(f"sm100_peak_128x64_c1x1{suf}", "peak", mac_1x1)
    if M > 128 and ctas_256x128 <= sm_count:
        if not has_epi and K >= 1024:
            if K >= 4096 and M % 256 == 0 and N % 256 == 0 and ctas_256x128 <= min(sm_count, mac_2x2 * 3):
                return "sm100_peak_256x128_c2x2_np_id", "peak", mac_2x2
            return "sm100_peak_256x128_c2x1_np_id", "peak", mac_2x1
        return _spec_epi(f"sm100_peak_256x128_c2x1_st{suf}", "peak", mac_2x1)
    if ctas_128x128 <= sm_count:
        return _spec_epi(f"sm100_peak_128x128_c1x1{suf}", "peak", mac_1x1)
    if M > 128 and ctas_256x192 <= sm_count:
        return _spec_epi(f"sm100_peak_256x192_c2x1{suf}", "peak", mac_2x1)
    if ctas_128x192 <= sm_count:
        return _spec_epi(f"sm100_peak_128x192_c1x1{suf}", "peak", mac_1x1)
    if not has_epi and N % 256 == 0 and K >= 2048:
        if K >= 4096 and ((M + 127) // 128) % 2 == 1 and ctas_128x256 <= sm_count:
            return "sm100_peak_128x256_c1x1_id", "peak", mac_1x1
        if M > 128 and ctas_256x256 <= sm_count:
            m_cl_256 = (M + 255) // 256
            n_cl_256 = N // 256
            if min(m_cl_256, n_cl_256) <= 4:
                return "sm100_peak_256x256_c2x1_np_id", "peak", mac_2x1
            if K >= 4096:
                if n_cl_256 % 8 == 0:
                    return "sm100_peak_256x256_c2x1_st_sw8_id", "peak", mac_2x1
                if n_cl_256 % 4 == 0:
                    return "sm100_peak_256x256_c2x1_st_sw4_id", "peak", mac_2x1
                return "sm100_peak_256x256_c2x1_st_sw1_id", "peak", mac_2x1

    # Tier 2: Multi-Wave Peak-MFU Non-Swap-AB kernels (100% 148-SM 2-CTA occupancy, zero BN=64 compute halving!)
    if has_epi:
        if M <= 2048 and N <= 4096:
            if M >= 512 and ctas_256x128 <= sm_count * 2:
                return _spec_epi("sm100_peak_256x128_c2x1_st_epi", "peak", mac_2x1)
            return _spec_epi("sm100_peak_128x128_c1x1_epi", "peak", mac_1x1)
        if (
            M >= 2048
            and N >= 4096
            and K >= 2048
            and N % 256 == 0
            and (N // 256) % 4 == 0
            and _sm100_clc_clusters(M, N, 128, 256, 2, 1, 4) <= 65535
        ):
            return "sm100_peak_256x256_c2x1_clc_sw4_epi", "peak", mac_2x1
        if M >= 1024 and N >= 2048 and K % 256 == 0 and K >= 2048:
            return "sm100_peak_256x192_k256_c2x1_epi", "peak", mac_2x1
        return _spec_epi("sm100_peak_256x192_c2x1_epi", "peak", mac_2x1)

    if K <= 1024:
        if N % 512 == 0:
            return "sm100_peak_256x128_c2x1_st_sw4_id", "peak", mac_2x1
        return "sm100_peak_256x128_c2x1_st_id", "peak", mac_2x1

    # Single-M-cluster wide-N (128 < M <= 256, e.g. MLP gate_up M=160, 192): 256x192 restores Pass 1 PASS!
    if M <= 256:
        return "sm100_peak_256x192_c2x1_id", "peak", mac_2x1

    # Large compute-bound 2-WG NoSmem STG.E.NA.128 & CLC paths (M >= 4096)
    if M >= 8192 and K >= 8192 and N % 256 == 0 and N < 8192:
        if M < 16384:
            if M % 256 == 0 and N >= 2560 and N % 512 == 0 and ((M // 256) * (N // 512)) % mac_2x2 == 0:
                return "sm100_peak_256x256_c2x2_st_nm_id", "peak", mac_2x2
            return "sm100_peak_256x256_c2x1_st_sw1_id", "peak", mac_2x1
        m_cl_256 = (M + 255) // 256
        if m_cl_256 % 4 == 0:
            return "sm100_peak_256x256_c2x1_ns_nm4_id", "peak", mac_2x1
        return "sm100_peak_256x256_c2x1_ns_sw1_id", "peak", mac_2x1

    if (
        M >= 8192
        and N >= 8192
        and K >= 4096
        and N % 256 == 0
        and (N // 256) % 8 == 0
        and _sm100_clc_clusters(M, N, 128, 256, 2, 1, 8) <= 65535
    ):
        return "sm100_peak_256x256_c2x1_ns_clc_sw8_id", "peak", mac_2x1

    if (
        M >= 4096
        and N >= 8192
        and K >= 4096
        and N % 256 == 0
        and (N // 256) % 4 == 0
        and _sm100_clc_clusters(M, N, 128, 256, 2, 1, 4) <= 65535
    ):
        return "sm100_peak_256x256_c2x1_clc_sw4_id", "peak", mac_2x1

    # Exact-wave 2x2 4-CTA A+SFB-multicast (2-CTA 256x256 tile, cluster(2,2), 32 uniform clusters = 4/GPC * 8 GPCs):
    # Halves A TMA traffic with 100% wave efficiency when total 2x2 clusters is an exact multiple of mac_2x2!
    if (
        not has_epi
        and 2048 <= M <= 8192
        and M % 256 == 0
        and N % 512 == 0
        and ((M >= 4096 and N >= 1024 and K >= 2048) or (N >= 2560 and K >= 2560))
        and ((M // 256) * (N // 512)) % mac_2x2 == 0
    ):
        return "sm100_peak_256x256_c2x2_st_nm_id", "peak", mac_2x2

    # Long-K 8-CTA 2x4 4-way A+SFA multicast CLC (matching nvjet_sm103_qqtst_128x128_128x8_2x4_2cta_h_bz):
    # On mlp_dn M=2048 (2048, 2560, 9728), 40 2x4 clusters across 16 active 2x4 slots = 3 waves (identical 3-wave
    # depth to 160 2x1 clusters across 74 slots) while cutting A TMA traffic 4x with 8 AB stages + pre-PDL prefetch!
    if (
        not has_epi
        and 2048 <= M <= 4096
        and M % 256 == 0
        and N >= 2048
        and N % 512 == 0
        and K >= 8192
    ):
        waves_128_2x4 = math.ceil(((M // 256) * (N // 512)) / mac_2x4_clc)
        waves_128_2x1 = math.ceil(((M // 256) * (N // 128)) / mac_2x1)
        if (
            waves_128_2x4 <= waves_128_2x1
            and waves_128_2x4 <= 3
            and _sm100_clc_clusters(M, N, 128, 128, 2, 4, 1, False) <= 65535
        ):
            # R6 folded directly into base cascade: 2-SM 256x192 beats 8-CTA 2x4 CLC on these long-K cells.
            return "sm100_peak_256x192_c2x1_id", "peak", mac_2x1

    # Unified 74-slot (148-SM) wave-cost selector across full-width BN >= 128 2-SM c(2, 1) tiles
    m_cl = (M + 255) // 256
    n_192 = (N + 191) // 192
    k192_ok = M >= 2048 and N % 192 == 0 and K >= 4096 and K % 256 == 0
    kname_192 = "sm100_peak_256x192_k256_c2x1_id" if k192_ok else "sm100_peak_256x192_c2x1_id"
    w_192 = 0.73 if k192_ok else 0.75

    if M >= 4096 and N % 512 == 0 and K >= 16384 and K % 256 == 0:
        kname_128 = "sm100_peak_256x128_k256_c2x1_sw4_id"
        w_128 = 0.485
    elif N % 512 == 0 and M >= 1024:
        kname_128 = "sm100_peak_256x128_c2x1_st_sw4_id"
        w_128 = 0.50
    else:
        kname_128 = "sm100_peak_256x128_c2x1_st_id"
        w_128 = 0.50

    candidates: list[tuple[float, str, int]] = [
        (math.ceil((m_cl * (N // 128)) / mac_2x1) * w_128, kname_128, mac_2x1),
        (math.ceil((m_cl * n_192) / mac_2x1) * w_192 * (n_192 * 192 / N), kname_192, mac_2x1),
    ]
    if M >= 1024 and N % 256 == 0 and K >= 2048:
        if N >= 16384 and (N // 256) % 4 == 0 and _sm100_clc_clusters(M, N, 128, 256, 2, 1, 4) <= 65535:
            kname_256 = "sm100_peak_256x256_c2x1_clc_sw4_id"
        elif M <= 1024 and (N // 256) % 4 == 0:
            kname_256 = "sm100_peak_256x256_c2x1_st_sw4_id"
        else:
            kname_256 = "sm100_peak_256x256_c2x1_st_sw1_id"
        candidates.append((math.ceil((m_cl * (N // 256)) / mac_2x1) * 0.85, kname_256, mac_2x1))
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1], "peak", candidates[0][2]


# Identity-call (no bias / residual / activation) route fixes R1-R7 (B300 dense attribution, ATTRIBUTION.md r2).
# Each rule keys on the kernel the cascade above picked (the "main route") plus (M, N, K), and replaces it with an
# existing AOT kernel that the official dense worker measured faster for those cells. Epilogue calls never reach this
# function. Everything the rules do not match keeps the main route, launch arguments included.
_R5_FROM_PREFIXES = ("sm100_peak_256x128_c2x1", "sm100_peak_256x256_c2x1", "sm100_peak_256x256_c2x2")


def _sm100_identity_route_fixes(
    M: int, N: int, K: int, sm_count: int, kname: str, kind: str, extra: int, weights_ready: bool
) -> tuple[str, str, int]:
    """Apply the identity-call route fixes to the cascade's (kname, kind, extra). New launch arguments follow the
    cascade's own formulas for the new kernel (peak: max_active_clusters by cluster shape; sp: wf_stages)."""
    mac_1x1 = sm_count
    mac_2x1 = max(1, sm_count // 2)
    mac_4x1 = 33 if sm_count == 148 else max(1, sm_count // 4)
    mac_2x2 = 32 if sm_count == 148 else max(1, sm_count // 4)

    # R1: 1-wave swap-AB band (128 < M <= 192, K <= 2560; wqkv 6144x2560 / 5120x2048 M=129..192): the 1-SM 128x64
    # swap-AB tile instead of the 2-SM 256x64 one (same CTA count; 0.3.0's decode row uses this 1-SM 128x64 form).
    # wf_stages as the cascade computes it for its 1-SM sp tile.
    if kname == "sm100_sp_256x64_c2x1_id" and 128 < M <= 192 and K <= 2560:
        tuning = get_tuning_table(10)
        pdl = dense_pdl_flag(tuning["families"]["dense_smallm"])
        wf_1 = 4 if (pdl and weights_ready) else 0
        k_blks = K // 128
        wf_sp = wf_1 if k_blks >= 5 else (min(wf_1, 2) if k_blks >= 4 else 0)
        return "sm100_sp_128x64_id", "sp", wf_sp

    # R3: ultra-short K (K <= 512) once 1-SM 128x128 needs more than two waves: 1-SM 128x256 while its tiles fit two
    # waves, else the 2-SM 256x192 TileK-256 tile (shared_down M >= 4096; M=2048 keeps 128x128).
    if kname == "sm100_peak_128x128_c1x1_id" and K <= 512 and M > 256:
        m128 = (M + 127) // 128
        if m128 * ((N + 127) // 128) > 2 * sm_count:
            if N % 256 == 0 and m128 * (N // 256) <= 2 * sm_count:
                return "sm100_peak_128x256_c1x1_id", "peak", mac_1x1
            if K % 256 == 0:
                return "sm100_peak_256x192_k256_c2x1_id", "peak", mac_2x1

    is_c2x2 = kname == "sm100_peak_256x256_c2x2_st_nm_id"
    # R5 / R4 leave the exact-wave 2x2 route alone at M <= 2048 (wqkv 6144x2560 M=2048: no evidence either way).
    if not (is_c2x2 and M <= 2048):
        # R5: wide N, mid/large M on a 2-SM 256x128 / 256x256 tile: the 2-SM 256x192 tile when it needs fewer waves
        # (74 cluster slots) than 256x128, at most one more than 256x256, and no more wave-padded columns than
        # 256x256 (w192 * 192 <= w256 * 256; keeps wqkv_gated 9216x2048 M=1024, where 192 measured neutral).
        if kname.startswith(_R5_FROM_PREFIXES) and 512 <= M <= 4096 and (N >= 4096 or (M <= 2048 and N >= 2560)):
            m_cl = (M + 255) // 256
            w128, w192, w256 = (math.ceil(m_cl * ((N + t - 1) // t) / mac_2x1) for t in (128, 192, 256))
            allow_extra_waves = (kname == "sm100_peak_256x256_c2x1_clc_sw4_id" and M <= 2048)
            if w192 < w128 and (allow_extra_waves or w192 <= w256 + 1) and w192 * 192 <= w256 * 256:
                return "sm100_peak_256x192_c2x1_id", "peak", mac_2x1
        # R4: exact-wave 2x2 (4-CTA clusters: 32 resident = 128 of 148 SMs) at N >= 4096: the 256x256 c2x1 static tile
        # (148 SMs). N < 4096 keeps 2x2 (wo / down M=8192 are fastest on it).
        if is_c2x2 and N >= 4096:
            return "sm100_peak_256x256_c2x1_st_sw1_id", "peak", mac_2x1

    # R7: single cells (official dense worker A/B, one cell each).
    if kname == "sm100_peak_256x128_c2x1_st_sw4_id" and (M, N, K) == (4096, 2560, 9728):    # down M=4096
        return "sm100_peak_256x128_c4x1_st_id", "peak", mac_4x1
    if kname == "sm100_peak_256x128_c2x1_st_sw4_id" and (M, N, K) == (4096, 2560, 4096):    # wo M=4096
        return "sm100_peak_256x256_c2x2_st_nm_id", "peak", mac_2x2
    if kname in ("sm100_peak_256x128_c2x1_st_id", "sm100_peak_256x128_c2x1_np_id") and (M, N, K) == (256, 9216, 2048):  # wqkv_gated M=256
        return "sm100_peak_128x128_c1x1_id", "peak", mac_1x1

    return kname, kind, extra


def _sm100_pick_dense_kernel(
    M: int,
    N: int,
    K: int,
    has_epi: bool,
    ctx: DeviceContext,
    *,
    has_res: bool = False,
    act_code: int = 0,
    weights_ready: bool = True,
) -> tuple[str, str, int]:
    """The B300 dense route: the rule cascade (_sm100_pick_dense_kernel_base), then, for identity calls only, the
    route fixes R1-R7 (_sm100_identity_route_fixes). Returns (kernel_name, kind, extra) as the cascade does."""
    kname, kind, extra = _sm100_pick_dense_kernel_base(
        M, N, K, has_epi, ctx, has_res=has_res, act_code=act_code, weights_ready=weights_ready
    )
    if has_epi:
        return kname, kind, extra
    return _sm100_identity_route_fixes(M, N, K, max(1, ctx.sm_count), kname, kind, extra, weights_ready)


def _sm100_pick_mxfp4_kernel(
    M: int, N: int, K: int, has_epi: bool, sm: int, decode_m_max: int, prefetch: bool,
) -> tuple[str, str, int]:
    """Select a packed E2M1 x E4M3 kernel, with the same launch ABI as MXFP8.

    The TMA descriptors clip the last N tile even for swap-AB. Count partial
    tiles here, in particular the last 64 rows of N=12352.
    """
    suf = "_epi" if has_epi else "_id"
    tn = (N + 127) // 128
    kb = K // 128
    wf = 2 if prefetch and kb >= 8 else 0
    pairs = max(1, sm // 2)

    # Split K only when the resulting work fits in one wave.
    if M <= min(decode_m_max, 64):
        decode_tile = 8 if M <= 8 else 16 if M <= 16 else 32 if M <= 32 else 64
        min_s4 = 16 if decode_tile == 8 or (decode_tile == 64 and tn <= 16) else 32
        min_s2 = 8 if decode_tile == 8 else 10 if decode_tile == 16 else 16
        if 4 * tn <= sm and kb >= min_s4:
            return f"sm100_sk_128x{decode_tile}_s4{suf}_fp4", "sk", wf
        if 2 * tn <= sm and kb >= min_s2:
            return f"sm100_sk_128x{decode_tile}_s2{suf}_fp4", "sk", wf
        return f"sm100_sp_128x{decode_tile}{suf}_fp4", "sp", wf
    if M <= decode_m_max:
        if 8 * tn <= sm and (kb >= 32 or (kb >= 8 and 8 * tn <= 96)):
            return f"sm100_sk_128x64_s4{suf}_fp4", "sk", wf
        if 4 * tn <= sm and (kb >= 16 or (kb >= 8 and 4 * tn <= 80)):
            return f"sm100_sk_128x64_s2{suf}_fp4", "sk", wf
        if 2 * tn <= sm and K <= 2560:
            return f"sm100_sp_128x64{suf}_fp4", "sp", wf

    if M <= 384 and tn <= 16:
        tiles = ((M + 63) // 64) * tn
        if kb >= 32 and tiles * 4 <= sm:
            return f"sm100_sk_128x64_s4{suf}_fp4", "sk", wf
        if (kb >= 32 or (M <= 256 and kb >= 16)) and tiles * 2 <= sm:
            return f"sm100_sk_128x64_s2{suf}_fp4", "sk", wf
        if M <= 256 and kb <= 8 and tiles <= sm:
            return f"sm100_sp_128x64{suf}_fp4", "sp", wf

    # Prefer a single wave of independent 1-SM tiles for short K. Otherwise
    # use 2-SM instructions when all clusters can run concurrently.
    m128, m256 = (M + 127) // 128, (M + 255) // 256
    n192 = (N + 191) // 192
    if m128 * ((N + 63) // 64) <= sm:
        return f"sm100_peak_128x64_c1x1{suf}_fp4", "peak", sm
    if has_epi and K <= 2560 and m128 * tn <= sm:
        return f"sm100_peak_128x128_c1x1{suf}_fp4", "peak", sm
    if m256 * tn <= pairs:
        return f"sm100_peak_256x128_c2x1_st{suf}_fp4", "peak", pairs
    if m128 * tn <= sm:
        return f"sm100_peak_128x128_c1x1{suf}_fp4", "peak", sm
    if m256 * n192 <= pairs:
        return f"sm100_peak_256x192_c2x1{suf}_fp4", "peak", pairs
    if m128 * n192 <= sm:
        return f"sm100_peak_128x192_c1x1{suf}_fp4", "peak", sm
    if m256 * ((N + 255) // 256) <= pairs:
        if K <= 1024:
            return f"sm100_peak_128x128_c1x1{suf}_fp4", "peak", sm
        if not has_epi and N % 256 == 0:
            if M >= 2048 and M % 256 == 0 and N <= 2048:
                return "sm100_peak_128x256_c1x1_id_fp4", "peak", sm
            return "sm100_peak_256x256_c2x1_st_sw8_id_fp4", "peak", pairs

    # Cluster launch control encodes its cluster index in gridDim.z.
    clc = _sm100_clc_clusters(M, N, 128, 256, 2, 1, 4) <= 65535
    if has_epi:
        if M <= 2048 and N <= 4096:
            return "sm100_peak_128x128_c1x1_epi_fp4", "peak", sm
        if M >= 2048 and N >= 4096 and K >= 2048 and clc:
            return "sm100_peak_256x256_c2x1_clc_sw4_epi_fp4", "peak", pairs
        if M >= 4096 and N == 2048 and K >= 2048:
            return "sm100_peak_256x128_c2x1_st_epi_fp4", "peak", pairs
        return "sm100_peak_256x192_c2x1_epi_fp4", "peak", pairs
    if M >= 2048 and N >= 8192 and (M >= 4096 or K >= 4096) and clc:
        return "sm100_peak_256x256_c2x1_clc_sw4_id_fp4", "peak", pairs
    if M >= 2048 and M % 256 == 0 and N <= 2048 and N % 256 == 0 and K >= 2048:
        return "sm100_peak_128x256_c1x1_id_fp4", "peak", sm
    if M >= 1024 and N == 2048 and K <= 2560:
        return "sm100_peak_128x256_c1x1_id_fp4", "peak", sm
    if M >= 256 and N >= 1280:
        return "sm100_peak_256x192_c2x1_id_fp4", "peak", pairs
    return "sm100_peak_256x256_c2x1_st_sw8_id_fp4", "peak", pairs


def _sm100_pick_mxfp4_qout_kernel(M: int, N: int, sm: int) -> tuple[str, bool]:
    m128 = (M + 127) // 128
    if m128 * (N // 64) <= sm:
        return "sm100_qout_128x64_c1x1_fp4", False
    if m128 * (N // 128) <= sm:
        return "sm100_qout_128x128_c1x1_fp4", False
    if M <= 640:
        return "sm100_qout_128x64_c1x1_fp4", False
    return "sm100_qout_256x128_c2x1_fp4", True


def _sm100_pick_qout_kernel(M: int, N: int, sm_count: int) -> tuple[str, bool]:
    """Select the SM100 fused quantized-output GEMM kernel -> (kname, use_2sm)."""
    sms = max(1, sm_count)
    ctas_q128x64 = ((M + 127) // 128) * max(1, N // 64)
    ctas_q256x128 = ((M + 255) // 256) * max(1, N // 128) * 2
    ctas_q128x128 = ((M + 127) // 128) * max(1, N // 128)
    ctas_q128x192 = ((M + 127) // 128) * max(1, (N + 191) // 192)

    if ctas_q128x64 <= sms:
        return "sm100_qout_128x64_c1x1", False
    if M > 128 and ctas_q256x128 <= sms:
        return "sm100_qout_256x128_c2x1", True
    if ctas_q128x128 <= sms:
        return "sm100_qout_128x128_c1x1", False
    if ctas_q128x192 <= sms:
        return "sm100_qout_128x192_c1x1", False
    return "sm100_qout_256x128_c2x1", True


_SM100_TILE_RE = re.compile(r"_(?:sk|sp|peak|qout)_(\d+)x(\d+)")
_SM100_CLUSTER_RE = re.compile(r"_c(\d+)x(\d+)")
_SM100_SPLITK_RE = re.compile(r"_s(\d+)_")


def _parse_sm100_kernel_meta(
    kname: str, kind: str
) -> tuple[tuple[int, int, int], tuple[int, int, int], int]:
    """Parse (tile=(bm, bn, bk), cluster=(cm, cn, 1), split_k) from canonical SM100 kernel_id."""
    tm_m = _SM100_TILE_RE.search(kname)
    d0, d1 = (int(tm_m.group(1)), int(tm_m.group(2))) if tm_m else (128, 128)
    bk = 256 if "_k256_" in kname else 128
    if kind in ("sk", "sp"):
        # Swap-AB kernels name (N_tile x M_tile): report canonical (M_tile, N_tile, K_tile).
        tile = (d1, d0, bk)
    else:
        tile = (d0, d1, bk)

    split_k = 1
    if kind == "sk":
        sm_sk = _SM100_SPLITK_RE.search(kname)
        split_k = int(sm_sk.group(1)) if sm_sk else 2
        cluster = (1, split_k, 1)
    else:
        cm_m = _SM100_CLUSTER_RE.search(kname)
        cluster = (int(cm_m.group(1)), int(cm_m.group(2)), 1) if cm_m else (1, 1, 1)
    return tile, cluster, split_k


@cached_planner(maxsize=4096)
def _plan_sm100_dense_cached(
    M: int,
    N: int,
    K: int,
    has_bias: bool,
    has_res: bool,
    act_code: int,
    quantized: bool,
    weights_ready: bool,
    sm_count: int,
    sm_minor: int,
    pdl_smallm: int,
    pdl_mxfp8: int,
    decode_m_max: int,
    dtype: str,
) -> LaunchPlan:
    """Pure scalar-keyed cached SM100/SM103 LaunchPlan builder (single source of truth)."""
    sm = max(1, sm_count)
    arch = "sm_103a" if sm_minor >= 3 else "sm_100f"
    epi = epilogue_label(has_bias, has_res, act_code, quantized=quantized)
    fp4 = dtype == "mxfp4"
    in_layout = f"{dtype}_1x32_ue8m0_tcgen05" if dtype in ("mxfp8", "mxfp4") else f"{dtype}_tcgen05"

    if quantized:
        qout = _sm100_pick_mxfp4_qout_kernel if fp4 else _sm100_pick_qout_kernel
        kname, use_2sm = qout(M, N, sm)
        mac = max(1, sm // 2) if use_2sm else sm
        pdl_qout = (2 if (weights_ready and K >= 512) else 1) if pdl_mxfp8 else 0
        tile, cluster, split_k = _parse_sm100_kernel_meta(kname, "qout")
        grid_x = mac * (cluster[0] * cluster[1])
        return LaunchPlan(
            arch=arch,
            op_family="sm100.cascade",
            kernel_id=kname,
            grid=(grid_x, 1, 1),
            cluster=cluster,
            tile=tile,
            split_k=split_k,
            input_layout=in_layout,
            output_layout="mxfp8_1x32_ue8m0_tcgen05",
            workspace=ZERO_WORKSPACE,
            pdl=bool(pdl_qout),
            weights_ready=bool(weights_ready),
            epilogue=epi,
            extra=(
                ("kind", "qout"),
                ("mac", mac),
                ("pdl_flag", pdl_qout),
                ("route_tier", "sm100.cascade"),
            ),
        )

    has_epi = has_bias or has_res or (act_code != 0)
    if fp4:
        kname, kind, extra = _sm100_pick_mxfp4_kernel(
            M, N, K, has_epi, sm, decode_m_max, bool(pdl_smallm and weights_ready)
        )
    else:
        ctx = DeviceContext(0, 10, sm_minor, sm, 232448, arch)
        kname, kind, extra = _sm100_pick_dense_kernel(
            M, N, K, has_epi, ctx, has_res=has_res, act_code=act_code, weights_ready=weights_ready
        )
    tile, cluster, split_k = _parse_sm100_kernel_meta(kname, kind)
    route_tier = "sm100.decode" if kind in ("sk", "sp") else "sm100.cascade"

    if kind == "sk":
        bm, bn, _ = tile
        grid_x = max(1, (M + bm - 1) // bm) * max(1, (N + bn - 1) // bn) * split_k
        mac = sm
        pdl_val = pdl_smallm
    elif kind == "sp":
        mac = max(1, sm // 2) if "_c2x1_" in kname else sm
        grid_x = mac * (cluster[0] * cluster[1])
        pdl_val = pdl_smallm
    else:
        mac = extra
        grid_x = mac * (cluster[0] * cluster[1])
        pdl_val = (2 if (weights_ready and K >= 512) else 1) if pdl_mxfp8 else 0

    return LaunchPlan(
        arch=arch,
        op_family=route_tier,
        kernel_id=kname,
        grid=(grid_x, 1, 1),
        cluster=cluster,
        tile=tile,
        split_k=split_k,
        input_layout=in_layout,
        output_layout="bf16_row_major",
        workspace=ZERO_WORKSPACE,
        pdl=bool(pdl_val),
        weights_ready=bool(weights_ready),
        epilogue=epi,
        extra=(
            ("kind", kind),
            ("launch_extra", extra),
            ("mac", mac),
            ("pdl_flag", pdl_val),
            ("route_tier", route_tier),
        ),
    )


def plan_sm100_dense(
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
    weights_ready: bool = True,
) -> LaunchPlan:
    """Return the cached SM100/SM103 LaunchPlan for (M, N, K, epilogue, weights_ready)."""
    tuning = get_tuning_table(10)
    pdl_smallm = dense_pdl_flag(tuning["families"]["dense_smallm"])
    pdl_mxfp8 = dense_pdl_flag(tuning["families"]["dense_mxfp8"])
    decode_m_max = int(tuning["host_family_select"].get("smallm_m_max", 128))
    return _plan_sm100_dense_cached(
        int(M),
        int(N),
        int(K),
        bool(has_bias),
        bool(has_res),
        int(act_code),
        bool(quantized),
        bool(weights_ready),
        max(1, int(ctx.sm_count)),
        int(ctx.sm_minor),
        int(pdl_smallm),
        int(pdl_mxfp8),
        int(decode_m_max),
        str(dtype),
    )

class DenseSM100(DenseBase):
    """Blackwell datacenter (sm_100f / sm_103a) dense MXFP8 / MXFP4A8 / BSFP8 GEMM launcher."""

    def __init__(self, ctx: DeviceContext) -> None:
        super().__init__(ctx)
        tuning = get_tuning_table(10)
        fams = tuning["families"]
        self._tuned_pdl_sm = 1 if int(fams["dense_smallm"].get("pdl_enabled", 1)) != 0 else 0
        self._tuned_pdl_mx = 1 if int(fams["dense_mxfp8"].get("pdl_enabled", 1)) != 0 else 0
        self._decode_m_max = int(tuning["host_family_select"].get("smallm_m_max", 128))
        self._sm_minor = int(ctx.sm_minor)

    def _require_residual_aligned16(
        self, op: str, residual: Optional[torch.Tensor], M: int, N: int
    ) -> None:
        if residual is not None and (residual.data_ptr() % 16 != 0 or (M > 1 and (N * 2) % 16 != 0)):
            raise NotImplementedError(
                f"{op} ({self.ctx.arch_label}): residual rows must be 16-byte aligned "
                f"(got ptr%16={residual.data_ptr() % 16})"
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
    ) -> LaunchPlan:
        pdl_on = get_config().pdl_enabled
        return _plan_sm100_dense_cached(
            M,
            N,
            K,
            has_bias,
            has_res,
            act_code,
            quantized,
            weights_ready,
            self.sm_count,
            self._sm_minor,
            self._tuned_pdl_sm if pdl_on else 0,
            self._tuned_pdl_mx if pdl_on else 0,
            self._decode_m_max,
            dtype,
        )

    def _launch_dense_mxfp8(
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
        weights_ready: bool = True,
        dtype: str = "mxfp8",
    ) -> torch.Tensor:
        self._require_residual_aligned16(f"fish_scales_ops::linear_{dtype}_raw", residual, M, N)
        dev = x_fp8.device
        y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        has_epi = (has_bias != 0) or (has_res != 0) or (act_code != 0)
        lp = self.plan(
            M,
            N,
            K,
            has_bias=(has_bias != 0),
            has_res=(has_res != 0),
            act_code=act_code,
            quantized=False,
            weights_ready=weights_ready,
            dtype=dtype,
        )
        kname = lp.kernel_id
        kind = lp.extra[0][1]
        extra = lp.extra[1][1]
        mac = lp.extra[2][1]
        pdl_val = lp.extra[3][1]
        sfx_u8 = raw_flat_i32(sx_int32).view(torch.uint8)
        sfw_u8 = raw_flat_i32(sw_int32).view(torch.uint8)
        b_t = bias if bias is not None else dummy_bf16_1d(dev)
        r_t = residual if residual is not None else dummy_bf16_2d(dev)
        fn = get_kernel(kname, 10)
        log_stderr(f"sm100 dense route={kname} kind={kind} M={M} N={N} K={K} epi={int(has_epi)} pdl={int(lp.pdl)}")

        with device_guard(dev):
            if kind == "sk":
                fn(w_fp8, x_fp8, y, sfw_u8, sfx_u8, b_t, r_t, has_bias, has_res, act_code, extra, pdl_val)
            elif kind == "sp":
                fn(w_fp8, x_fp8, y, sfw_u8, sfx_u8, b_t, r_t, has_bias, has_res, act_code, extra, mac, pdl_val)
            else:
                fn(x_fp8, w_fp8, y, sfx_u8, sfw_u8, b_t, r_t, has_bias, has_res, act_code, extra, pdl_val)
        return y

    def _launch_dense_mxfp8_qout(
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
        *,
        weights_ready: bool = True,
        dtype: str = "mxfp8",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = x_fp8.device
        m_pad = ((M + 127) // 128) * 128
        xq = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=dev)
        sq = torch.empty((m_pad * (N >> 7),), dtype=torch.int32, device=dev)
        if M == 0 or N == 0:
            return xq, sq

        lp = self.plan(
            M,
            N,
            K,
            has_bias=(has_bias != 0),
            has_res=False,
            act_code=act_code,
            quantized=True,
            weights_ready=weights_ready,
            dtype=dtype,
        )
        kname = lp.kernel_id
        mac = lp.extra[1][1]
        pdl_qout = lp.extra[2][1]
        sfx_u8 = raw_flat_i32(sx_int32).view(torch.uint8)
        sfw_u8 = raw_flat_i32(sw_int32).view(torch.uint8)
        b_t = bias if bias is not None else dummy_bf16_1d(dev)
        fn = get_kernel(kname, 10)
        log_stderr(f"sm100 dense_qout route={kname} M={M} N={N} K={K} pdl={int(lp.pdl)}")

        with device_guard(dev):
            fn(x_fp8, w_fp8, xq.view(torch.uint32).reshape(-1), sq, sfx_u8, sfw_u8, b_t, has_bias, act_code, mac, pdl_qout)
        return xq, sq

    def linear_mxfp8_raw(
        self, x_fp8: torch.Tensor, w_fp8: torch.Tensor, sx_int32: torch.Tensor, sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor], residual: Optional[torch.Tensor], has_bias: int, has_res: int,
        act_code: int, M: int, N: int, K: int,
    ) -> torch.Tensor:
        return self._linear_mx_raw(
            "mxfp8", x_fp8, w_fp8, sx_int32, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K
        )

    def linear_mxfp8_quantized_raw(
        self, x_fp8: torch.Tensor, w_fp8: torch.Tensor, sx_int32: torch.Tensor, sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor], has_bias: int, act_code: int, M: int, N: int, K: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._linear_mx_quantized_raw(
            "mxfp8", x_fp8, w_fp8, sx_int32, sw_int32, bias, has_bias, act_code, M, N, K
        )

    def linear_mxfp4_raw(
        self, x_fp8: torch.Tensor, w_u8: torch.Tensor, sx_int32: torch.Tensor, sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor], residual: Optional[torch.Tensor], has_bias: int, has_res: int,
        act_code: int, M: int, N: int, K: int,
    ) -> torch.Tensor:
        return self._linear_mx_raw(
            "mxfp4", x_fp8, w_u8, sx_int32, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K
        )

    def linear_mxfp4_quantized_raw(
        self, x_fp8: torch.Tensor, w_u8: torch.Tensor, sx_int32: torch.Tensor, sw_int32: torch.Tensor,
        bias: Optional[torch.Tensor], has_bias: int, act_code: int, M: int, N: int, K: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._linear_mx_quantized_raw(
            "mxfp4", x_fp8, w_u8, sx_int32, sw_int32, bias, has_bias, act_code, M, N, K
        )

    def _linear_mx_raw(
        self,
        dtype: str,
        x_fp8: torch.Tensor,
        weight: torch.Tensor,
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
    ) -> torch.Tensor:
        op = f"fish_scales_ops::linear_{dtype}_raw"
        dev = x_fp8.device
        self._require_residual_aligned16(op, residual, M, N)
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if K == 0:
            return _zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
        x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        sw_c, sw_ready = _prepare_sm100_weight_scale(sw_int32)
        # If this op just enqueued a D2D copy for W or SW, disable pre-wait PDL TMA weight prefetch so the GEMM
        # waits on griddepcontrol_wait before reading the newly copied buffers.
        return self._launch_dense_mxfp8(
            x_c, w_c, sx_int32, sw_c, bias, residual, has_bias, has_res, act_code, M, N, K,
            weights_ready=(w_c is weight) and sw_ready,
            dtype=dtype,
        )

    def _linear_mx_quantized_raw(
        self,
        dtype: str,
        x_fp8: torch.Tensor,
        weight: torch.Tensor,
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
        if M == 0 or N == 0:
            m_pad = ((M + 127) // 128) * 128
            return (
                torch.empty((M, N), dtype=torch.float8_e4m3fn, device=dev),
                torch.empty((m_pad * (N >> 7),), dtype=torch.int32, device=dev),
            )
        if K == 0:
            y_bf16 = _zero_k_dense_bf16(M, N, dev, bias, None, act_code)
            return quantize_1x32_packed(y_bf16, True)
        x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        sw_c, sw_ready = _prepare_sm100_weight_scale(sw_int32)
        # Disable pre-wait PDL TMA weight prefetch (pdl_qout = 1) whenever this op just copied W or SW.
        return self._launch_dense_mxfp8_qout(
            x_c, w_c, sx_int32, sw_c, bias, has_bias, act_code, M, N, K,
            weights_ready=(w_c is weight) and sw_ready,
            dtype=dtype,
        )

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
        if N % 16 != 0:
            raise RuntimeError(f"{op}: N must be a multiple of 16 on sm_100/sm_103, got N={N}")
        self._require_residual_aligned16(op, residual, M, N)
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if sx.dtype == torch.float32:
            if int(sx.shape[1]) != K // 128:
                raise RuntimeError(f"sx.size(1) must be K/128; got {int(sx.shape[1])} for K={K}")
            sx_use = None if K == 0 else repack_fp8_act_scales(sx, check=False)
        elif sx.dtype == torch.int32:
            sx_use = sx
        else:
            raise RuntimeError(
                "sm_100/sm_103 FP8 scales must be FP32 (quantize_1x128_fp8) or int32 "
                "(quantize_1x128_fp8_packed / repack_fp8_act_scales)"
            )
        if sw.dtype == torch.float32:
            if int(sw.shape[1]) != K // 128:
                raise RuntimeError(f"sw.size(1) must be K/128; got {int(sw.shape[1])} for K={K}")
            sw_use = None if K == 0 else repack_fp8_wgt_scales(sw, check=False)
            sw_ready = False
        elif sw.dtype == torch.int32:
            if K == 0:
                sw_use, sw_ready = None, True
            else:
                sw_use, sw_ready = _prepare_sm100_weight_scale(sw)
        else:
            raise RuntimeError(
                "sm_100/sm_103 FP8 weight scales must be FP32 (quantize_128x128_fp8) or int32 "
                "(repack_fp8_wgt_scales)"
            )
        if K == 0:
            return _zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
        w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        return self._launch_dense_mxfp8(
            x_fp8, w_c, sx_use, sw_use, bias, residual, has_bias, has_res, act_code, M, N, K,
            weights_ready=(w_c is w_fp8) and sw_ready,
        )

    def linear_bf16(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        M: int,
        N: int,
        K: int,
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_bf16"
        req_align = 8 if (K % 512 == 0) else 4
        require_bf16_vector_aligned(x, M, K, req_align, op, "x")
        dev = x.device
        if w.device != dev:
            raise RuntimeError(f"{op}: x and w must be on {dev}")
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if K == 0:
            return torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
        if N % 16 != 0:
            raise RuntimeError(f"fish_scales_ops::linear_fp8: N must be a multiple of 16 on sm_100/sm_103, got N={N}")
        x_q, sx = quantize_1x128_packed(x, True)
        w_q, sw_f32 = quantize_128x128(w, True)
        sw = repack_fp8_wgt_scales(sw_f32, check=False)
        return self._launch_dense_mxfp8(x_q, w_q, sx, sw, None, None, 0, 0, 0, M, N, K, weights_ready=False)


def select_dense_swiglu_route(sm_count: int, M: int, I: int, K: int, tuned: dict) -> tuple[bool, int, int]:
    """S2 route of the fused dense SwiGLU gate/up kernel: sm_90 only (_ops/dense/sm90.py); never taken on this arch."""
    del sm_count, M, I, K, tuned
    return False, 0, 0
