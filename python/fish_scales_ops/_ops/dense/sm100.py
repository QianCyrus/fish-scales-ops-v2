"""SM100/SM103 (B200 / B300) CuTe-DSL AOT Dense MXFP8 & Quantized-Out launcher."""
from __future__ import annotations

import math
from typing import Optional

import torch

from ..._core.buffers import dummy_bf16_1d, dummy_bf16_2d
from ..._core.config import log_stderr
from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.loader import get_kernel, get_tuning_table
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


def _sm100_clc_clusters(M: int, N: int, tm: int, tn: int, cm: int, cn: int, sw: int) -> int:
    """Upper bound on CLC gridDim.z clusters (must be <= 65535 for CUDA launch)."""
    m_ctas = (M + tm - 1) // tm
    n_ctas = (N + tn - 1) // tn
    m_cl = (m_ctas + cm - 1) // cm
    n_cl = (n_ctas + cn - 1) // cn
    if sw > 1:
        n_cl = ((n_cl + sw - 1) // sw) * sw
    return m_cl * n_cl


_NO_RES_PEAK_MAP: dict[str, str] = {
    "sm100_peak_128x128_c1x1_epi": "sm100_peak_128x128_c1x1_bias",
    "sm100_peak_128x192_c1x1_epi": "sm100_peak_128x192_c1x1_bias",
    "sm100_peak_256x128_c2x1_st_epi": "sm100_peak_256x128_c2x1_st_bias",
    "sm100_peak_256x192_c2x1_epi": "sm100_peak_256x192_c2x1_bias",
}


def _sm100_pick_dense_kernel(
    M: int,
    N: int,
    K: int,
    has_epi: bool,
    ctx: DeviceContext,
    *,
    has_res: bool = False,
) -> tuple[str, str, int]:
    """Select empirically optimal B300 CuTe-DSL AOT dense kernel.

    Returns (kernel_name, kind, extra) where:
      - kind == 'sk': Swap-AB in-cluster DSMEM Split-K (extra = wf_stages)
      - kind == 'sp': Swap-AB persistent (extra = wf_stages)
      - kind == 'peak': Non-swap-AB Peak-MFU (extra = max_active_clusters)
    """
    sm_count = max(1, ctx.sm_count)
    mac_1x1 = sm_count
    mac_2x1 = max(1, sm_count // 2)
    mac_2x2 = max(1, sm_count // 4)
    suf = "_epi" if has_epi else "_id"

    def _spec_epi(kname: str, kind: str, extra: int) -> tuple[str, str, int]:
        if has_epi and not has_res:
            mapped = _NO_RES_PEAK_MAP.get(kname)
            if mapped is not None:
                return mapped, kind, extra
        return kname, kind, extra

    # Non-128-multiple N (e.g. linear_fp8 with N=64) -> non-swap-AB 1-SM 128x64
    if N % 128 != 0:
        return f"sm100_peak_128x64_c1x1{suf}", "peak", mac_1x1

    tuning = get_tuning_table(10)
    sm_cfg = tuning["families"]["dense_smallm"]
    pdl = dense_pdl_flag(sm_cfg)
    decode_m_max = int(tuning["host_family_select"].get("smallm_m_max", 128))
    wf_min_k = int(sm_cfg.get("splitk_min_k_blocks", 8))
    wf_1 = 2 if pdl else 0

    tiles_n = N // 128
    k_blks = K // 128
    wf = wf_1 if k_blks >= wf_min_k else 0
    wf_2 = min(wf, 1)

    # Tier 0: Decode & narrow-N Swap-AB band (M <= 128)
    if M <= decode_m_max:
        if M <= 8:
            if tiles_n * 4 <= sm_count and k_blks >= 16:
                return f"sm100_sk_128x8_s4{suf}", "sk", wf
            if tiles_n * 2 <= sm_count and k_blks >= 8:
                return f"sm100_sk_128x8_s2{suf}", "sk", wf
            return f"sm100_sp_128x8{suf}", "sp", wf
        if M <= 16:
            if tiles_n * 4 <= sm_count and k_blks >= 32:
                return f"sm100_sk_128x16_s4{suf}", "sk", wf
            if tiles_n * 2 <= sm_count and k_blks >= 10:
                return f"sm100_sk_128x16_s2{suf}", "sk", wf
            return f"sm100_sp_128x16{suf}", "sp", wf
        if M <= 32:
            if tiles_n * 4 <= sm_count and k_blks >= 32:
                return f"sm100_sk_128x32_s4{suf}", "sk", wf
            if tiles_n * 2 <= sm_count and k_blks >= 16:
                return f"sm100_sk_128x32_s2{suf}", "sk", wf
            return f"sm100_sp_128x32{suf}", "sp", wf
        if M <= 64:
            if tiles_n * 4 <= sm_count and k_blks >= 32:
                return f"sm100_sk_128x64_s4{suf}", "sk", wf
            if tiles_n * 2 <= sm_count and (k_blks >= 32 or (k_blks >= 16 and tiles_n <= 24)):
                return f"sm100_sk_128x64_s2{suf}", "sk", wf
            if N % 256 == 0 and k_blks > 8 and (N // 256) * 2 <= sm_count:
                return f"sm100_sp_256x64_c2x1{suf}", "sp", wf_2
            if tiles_n <= sm_count:
                return f"sm100_sp_128x64{suf}", "sp", wf
        else:
            # 64 < M <= 128: narrow-N Split-K; otherwise fall through to 1-wave Tier 1 (1x weight read!)
            if tiles_n * 8 <= sm_count and k_blks >= 16:
                return f"sm100_sk_128x64_s4{suf}", "sk", wf
            if tiles_n * 4 <= sm_count and (k_blks >= 16 or (k_blks >= 8 and tiles_n * 4 <= 80)):
                return f"sm100_sk_128x64_s2{suf}", "sk", wf

    # Tier 0b: Mid-M narrow-N DSMEM Split-K & 2-SM Swap-AB Persistent
    m_tiles64 = (M + 63) // 64
    if decode_m_max < M <= 384 and tiles_n <= 16:
        min_kb_s2 = 10 if tiles_n <= 12 else 16
        if m_tiles64 * tiles_n * 4 <= sm_count and k_blks >= 16:
            return f"sm100_sk_128x64_s4{suf}", "sk", wf
        if m_tiles64 * tiles_n * 2 <= sm_count and k_blks >= min_kb_s2:
            return f"sm100_sk_128x64_s2{suf}", "sk", wf

    ctas_256x64 = ((M + 255) // 256) * ((N + 63) // 64) * 2
    # 128 < M <= 192 wide-N short-K 1-wave Swap-AB Persistent (e.g. wqkv/fc1 N=5120/6144 -> 120..144 SMs in 1 wave)
    if 128 < M <= 192 and K <= 2560 and ctas_256x64 > sm_count and m_tiles64 * tiles_n <= sm_count:
        if N % 256 == 0:
            return f"sm100_sp_256x64_c2x1{suf}", "sp", wf_2
        return f"sm100_sp_128x64{suf}", "sp", wf

    # Mid-M narrow-N long-K 2-SM Swap-AB Persistent (Audio fc2/conv_out M=533/1079 N=1280, LLM wo/o M=288..576 N=2048)
    if 256 < M <= 640 and N % 256 == 0 and N <= 2048 and K >= 4096:
        if (N // 256) * m_tiles64 * 2 <= sm_count:
            return f"sm100_sp_256x64_c2x1{suf}", "sp", wf_2
    if 640 < M <= 1152 and N % 256 == 0 and N <= 1280 and K >= 4096:
        m_tiles128 = (M + 127) // 128
        if (N // 256) * m_tiles128 * 2 <= sm_count:
            return f"sm100_sp_256x128_c2x1{suf}", "sp", wf_2

    # Tier 1: 1-Wave Optimal Non-Swap-AB Selection (fill SMs in a single wave with minimal cold weight traffic)
    ctas_128x64 = ((M + 127) // 128) * ((N + 63) // 64)
    ctas_256x128 = ((M + 255) // 256) * ((N + 127) // 128) * 2
    ctas_128x128 = ((M + 127) // 128) * ((N + 127) // 128)
    ctas_256x192 = ((M + 255) // 256) * ((N + 191) // 192) * 2
    ctas_128x192 = ((M + 127) // 128) * ((N + 191) // 192)
    ctas_128x256 = ((M + 127) // 128) * ((N + 255) // 256)
    ctas_256x256 = ((M + 255) // 256) * ((N + 255) // 256) * 2

    if M > 128 and ctas_256x64 <= sm_count:
        return f"sm100_peak_256x64_c2x1{suf}", "peak", mac_2x1
    if ctas_128x64 <= sm_count:
        return f"sm100_peak_128x64_c1x1{suf}", "peak", mac_1x1
    if M > 128 and ctas_256x128 <= sm_count:
        return _spec_epi(f"sm100_peak_256x128_c2x1_st{suf}", "peak", mac_2x1)
    if ctas_128x128 <= sm_count:
        return _spec_epi(f"sm100_peak_128x128_c1x1{suf}", "peak", mac_1x1)
    if M > 128 and ctas_256x192 <= sm_count:
        return _spec_epi(f"sm100_peak_256x192_c2x1{suf}", "peak", mac_2x1)
    if ctas_128x192 <= sm_count:
        return _spec_epi(f"sm100_peak_128x192_c1x1{suf}", "peak", mac_1x1)
    if not has_epi and N % 256 == 0 and K > 1024:
        if ((M + 127) // 128) % 2 == 1 and ctas_128x256 <= sm_count:
            return "sm100_peak_128x256_c1x1_id", "peak", mac_1x1
        if ctas_256x256 <= sm_count:
            if (N // 256) % 8 == 0:
                return "sm100_peak_256x256_c2x1_st_sw8_id", "peak", mac_2x1
            return "sm100_peak_256x256_c2x1_st_sw1_id", "peak", mac_2x1

    # Tier 2: Multi-Wave Peak-MFU Non-Swap-AB kernels (zero swizzle-padding dummy-cluster cliffs!)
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

    # Ultra-short K (K <= 1024, e.g. shared_down K=512): double-buffered TMEM acc (256x128) avoids 1-acc epilogue stall
    if K <= 1024:
        return "sm100_peak_256x128_c2x1_st_id", "peak", mac_2x1

    if M < 1024:
        if M <= 256:
            return "sm100_peak_256x192_c2x1_id", "peak", mac_2x1
        m_cl = (M + 255) // 256
        n_192 = (N + 191) // 192
        candidates = [
            (math.ceil((m_cl * n_192) / mac_2x1) * 0.75 * (n_192 * 192 / N), "sm100_peak_256x192_c2x1_id", mac_2x1),
            (math.ceil((m_cl * (N // 128)) / mac_2x1) * 0.50, "sm100_peak_256x128_c2x1_st_id", mac_2x1),
            (math.ceil((m_cl * (N // 64)) / mac_2x1) * 0.25 * 1.03, "sm100_peak_256x64_c2x1_id", mac_2x1),
        ]
        if N % 256 == 0:
            candidates.append(
                (math.ceil((m_cl * (N // 256)) / mac_2x1) * 1.0, "sm100_peak_256x256_c2x1_st_sw1_id", mac_2x1)
            )
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1], "peak", candidates[0][2]

    # Large compute-bound 8-swizzle NoSmem CLC (strictly when (N // 256) % 8 == 0 -> zero dummy clusters!)
    if (
        M >= 8192
        and N >= 8192
        and K >= 4096
        and N % 256 == 0
        and (N // 256) % 8 == 0
        and _sm100_clc_clusters(M, N, 128, 256, 2, 1, 8) <= 65535
    ):
        return "sm100_peak_256x256_c2x1_ns_clc_sw8_id", "peak", mac_2x1

    # 4-CTA multicast 256x128 c(2,2) CLC (num_acc_stage=2, num_ab_stage=8, 2x A + 2x B multicast, 0 swizzle padding)
    if N % 256 == 0 and N >= 2560 and _sm100_clc_clusters(M, N, 128, 128, 2, 2, 1) <= 65535:
        if M <= 3072 or (N // 256) % 4 != 0:
            return "sm100_peak_256x128_c2x2_clc_id", "peak", mac_2x2

    if (
        M >= 4096
        and N >= 2048
        and N % 256 == 0
        and (N // 256) % 4 == 0
        and (N >= 8192 or (M >= 8192 and K >= 4096))
        and _sm100_clc_clusters(M, N, 128, 256, 2, 1, 4) <= 65535
    ):
        return "sm100_peak_256x256_c2x1_clc_sw4_id", "peak", mac_2x1

    if N % 256 == 0:
        m_cl = (M + 255) // 256
        n_192 = (N + 191) // 192
        eq_256 = math.ceil((m_cl * (N // 256)) / mac_2x1) * 1.0
        eq_192 = math.ceil((m_cl * n_192) / mac_2x1) * 0.75 * (n_192 * 192 / N)
        eq_128 = math.ceil((m_cl * (N // 128)) / mac_2x1) * 0.50
        if eq_256 <= eq_192 and eq_256 <= eq_128:
            return "sm100_peak_256x256_c2x1_st_sw1_id", "peak", mac_2x1
        if eq_128 < eq_192:
            return "sm100_peak_256x128_c2x1_st_id", "peak", mac_2x1

    if M >= 2048 and N >= 3072 and N <= 4096 and K % 256 == 0 and K >= 2048:
        return "sm100_peak_256x192_k256_c2x1_id", "peak", mac_2x1
    return "sm100_peak_256x192_c2x1_id", "peak", mac_2x1


class DenseSM100(DenseBase):
    """Blackwell datacenter (sm_100f / sm_103a) dense MXFP8 / BSFP8 GEMM launcher."""

    def _require_residual_aligned16(
        self, op: str, residual: Optional[torch.Tensor], M: int, N: int
    ) -> None:
        if residual is not None and (residual.data_ptr() % 16 != 0 or (M > 1 and (N * 2) % 16 != 0)):
            raise NotImplementedError(
                f"{op} ({self.ctx.arch_label}): residual rows must be 16-byte aligned "
                f"(got ptr%16={residual.data_ptr() % 16})"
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
    ) -> torch.Tensor:
        self._require_residual_aligned16("fish_scales_ops::linear_mxfp8_raw", residual, M, N)
        dev = x_fp8.device
        y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        has_epi = (has_bias != 0) or (has_res != 0) or (act_code != 0)
        kname, kind, extra = _sm100_pick_dense_kernel(M, N, K, has_epi, self.ctx, has_res=(has_res != 0))
        fam_key = "dense_smallm" if kind in ("sk", "sp") else "dense_mxfp8"
        pdl = dense_pdl_flag(get_tuning_table(10)["families"][fam_key])
        sfx_u8 = raw_flat_i32(sx_int32).view(torch.uint8)
        sfw_u8 = raw_flat_i32(sw_int32).view(torch.uint8)
        b_t = bias if bias is not None else dummy_bf16_1d(dev)
        r_t = residual if residual is not None else dummy_bf16_2d(dev)
        fn = get_kernel(kname, 10)
        log_stderr(f"sm100 dense route={kname} kind={kind} M={M} N={N} K={K} epi={int(has_epi)} pdl={pdl}")

        with device_guard(dev):
            if kind == "sk":
                fn(w_fp8, x_fp8, y, sfw_u8, sfx_u8, b_t, r_t, has_bias, has_res, act_code, extra, pdl)
            elif kind == "sp":
                mac = max(1, self.sm_count // 2) if "_c2x1_" in kname else self.sm_count
                fn(w_fp8, x_fp8, y, sfw_u8, sfx_u8, b_t, r_t, has_bias, has_res, act_code, extra, mac, pdl)
            else:
                fn(x_fp8, w_fp8, y, sfx_u8, sfw_u8, b_t, r_t, has_bias, has_res, act_code, extra, pdl)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = x_fp8.device
        m_pad = ((M + 127) // 128) * 128
        xq = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=dev)
        sq = torch.empty((m_pad * (N >> 7),), dtype=torch.int32, device=dev)
        if M == 0 or N == 0:
            return xq, sq

        sm_count = max(1, self.sm_count)
        ctas_q128x64 = ((M + 127) // 128) * (N // 64)
        ctas_q256x128 = ((M + 255) // 256) * (N // 128) * 2
        ctas_q128x128 = ((M + 127) // 128) * (N // 128)
        ctas_q128x192 = ((M + 127) // 128) * ((N + 191) // 192)

        if ctas_q128x64 <= sm_count:
            kname, use_2sm = "sm100_qout_128x64_c1x1", False
        elif M > 128 and ctas_q256x128 <= sm_count:
            kname, use_2sm = "sm100_qout_256x128_c2x1", True
        elif ctas_q128x128 <= sm_count:
            kname, use_2sm = "sm100_qout_128x128_c1x1", False
        elif ctas_q128x192 <= sm_count:
            kname, use_2sm = "sm100_qout_128x192_c1x1", False
        else:
            kname, use_2sm = "sm100_qout_256x128_c2x1", True
        mac = max(1, sm_count // 2) if use_2sm else sm_count
        pdl = dense_pdl_flag(get_tuning_table(10)["families"]["dense_mxfp8"])
        sfx_u8 = raw_flat_i32(sx_int32).view(torch.uint8)
        sfw_u8 = raw_flat_i32(sw_int32).view(torch.uint8)
        b_t = bias if bias is not None else dummy_bf16_1d(dev)
        fn = get_kernel(kname, 10)
        log_stderr(f"sm100 dense_qout route={kname} M={M} N={N} K={K} pdl={pdl}")

        with device_guard(dev):
            fn(x_fp8, w_fp8, xq.view(torch.uint32).reshape(-1), sq, sfx_u8, sfw_u8, b_t, has_bias, act_code, mac, pdl)
        return xq, sq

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
    ) -> torch.Tensor:
        op = "fish_scales_ops::linear_mxfp8_raw"
        dev = x_fp8.device
        self._require_residual_aligned16(op, residual, M, N)
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if K == 0:
            return _zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
        x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
        w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        return self._launch_dense_mxfp8(
            x_c, w_c, sx_int32, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K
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
        w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        return self._launch_dense_mxfp8_qout(
            x_c, w_c, sx_int32, sw_int32, bias, has_bias, act_code, M, N, K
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
        elif sw.dtype == torch.int32:
            sw_use = sw
        else:
            raise RuntimeError(
                "sm_100/sm_103 FP8 weight scales must be FP32 (quantize_128x128_fp8) or int32 "
                "(repack_fp8_wgt_scales)"
            )
        if K == 0:
            return _zero_k_dense_bf16(M, N, dev, bias, residual, act_code)
        return self._launch_dense_mxfp8(
            x_fp8, w_fp8, sx_use, sw_use, bias, residual, has_bias, has_res, act_code, M, N, K
        )

    def linear_qx(
        self,
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        sw: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        act: int = 0,
    ) -> torch.Tensor:
        raise RuntimeError(
            "linear_qx (runner path) is not available on sm_100/sm_103; use quantize_1x128_fp8_packed + "
            "linear_fp8 with UE8M0 weight scales (repack_fp8_wgt_scales) instead"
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
        return self._launch_dense_mxfp8(x_q, w_q, sx, sw, None, None, 0, 0, 0, M, N, K)
