"""SM120/SM121 (RTX 5090 / RTX PRO 6000) CuTe-DSL AOT Dense MXFP8, BSFP8, Small-M & BF16 launchers."""
from __future__ import annotations

from typing import Optional

import torch

from ..._core.buffers import dummy_f32, dummy_i32, dummy_u16, streamk_flags_i32
from ..._core.config import get_config, log_stderr
from ..._core.device_ctx import DeviceContext, device_guard
from ..._core.loader import get_kernel, get_tuning_table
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
    _validate_dense_epilogue,
    compute_split_k,
    dense_pdl_flag,
    parse_force_ksplit,
    raw_flat_i32,
)

_SMALLM_PREQUANT_KERNELS: dict[str, str] = {
    "m8_rt2": "dense_smallm_prequant_m8_sm120",
    "m8_rt1": "dense_smallm_prequant_m8_rt1_sm120",
    "m16_rt1": "dense_smallm_prequant_m16_rt1_sm120",
    "m64": "dense_smallm_prequant_sm120",
}

_SMALLM_BF16X_KERNELS: dict[str, str] = {
    "m8_rt2": "dense_smallm_bf16x_m8_sm120",
    "m8_rt1": "dense_smallm_bf16x_m8_rt1_sm120",
    "m16_rt1": "dense_smallm_bf16x_m16_rt1_sm120",
    "m64": "dense_smallm_bf16x_sm120",
}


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
    if bi != 0 or disable_sk or tiles <= 0 or total_kp < 4:
        return tiles, 0, min(max(1, tiles), sm_count)
    if tiles < sm_count:
        if total_kp < 16:
            return tiles, 0, tiles
        max_k = min(8, sm_count // tiles, total_kp // 4)
        if max_k >= 2:
            return 0, tiles, tiles * max_k
        if tiles * 5 <= sm_count * 4:
            return 0, tiles, sm_count
        return tiles, 0, tiles
    full_waves = tiles // sm_count
    rem = tiles - full_waves * sm_count
    if rem == 0:
        return tiles, 0, sm_count
    dp_eff = float(tiles) / float((full_waves + 1) * sm_count)
    fw1_cap = 0.92 if total_kp >= 16 else 0.80
    # 2-wave Stream-K (sk = sm + rem -> at most 2 CTAs/tile, zero multi-peer serial wait):
    # For full_waves == 1 (170 < tiles < 340), require K >= 1024 (total_kp >= 8) so partials stay amortized.
    if (full_waves >= 2 and dp_eff < 0.94) or (full_waves == 1 and total_kp >= 8 and dp_eff < fw1_cap):
        return (full_waves - 1) * sm_count, sm_count + rem, sm_count
    return tiles, 0, sm_count


def plan_mxfp8_dense(M: int, N: int, K: int, ctx: DeviceContext) -> tuple[int, int, int, int, int, int, int]:
    """Parameterized SM120 MXFP8 dense tile & split-K planner reading tuned/sm120a.json.

    Returns (tile_m, tile_n, stages, min_blocks, split_k, swizzle_log2, pdl).
    Every DP tile (256x128, 128x128, 128x64, 64x64, 32x64) accumulates along k=0,32,64,... identically.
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

    tiles_256 = ((M + 255) // 256) * max(1, N // 128)
    tiles_128 = ((M + 127) // 128) * max(1, N // 128)
    tiles_128x64 = ((M + 127) // 128) * max(1, N // 64)
    tiles_64 = ((M + 63) // 64) * max(1, N // 64)
    tiles_32 = ((M + 31) // 32) * max(1, N // 64)

    if bi == 0 and not cfg.disable_streamk and k_blocks > 1 and force >= 1:
        split_k = min(force, k_blocks)
        if split_k > 1:
            return 64, 64, 4, 2, split_k, swizzle_log2, pdl

    sk_ok = (bi == 0) and (not cfg.disable_streamk) and (force != 1)
    under_sk_k = (
        min(max_s, sm_count // max(1, tiles_128), k_blocks // 4)
        if (sk_ok and k_blocks >= 16)
        else 1
    )
    eff_tiles_128 = tiles_128 * max(1, under_sk_k)

    # Single-launch tile selection (using tuned ratio_num / ratio_den and sm_count wave-fill):
    if M >= 2048 and tiles_256 * 2 >= 3 * sm_count:
        return 256, 128, 3, 1, 1, swizzle_log2, pdl
    if (M >= 128 or (M >= 96 and tiles_64 > sm_count)) and eff_tiles_128 * ratio_den >= sm_count * ratio_num:
        return 128, 128, 2, 1, 1, swizzle_log2, pdl
    if (M >= 256 and tiles_128x64 * ratio_den >= sm_count * ratio_num) or (M >= 128 and tiles_64 > sm_count):
        return 128, 64, 2, 1, 1, swizzle_log2, pdl
    if (M >= 128 and tiles_64 * ratio_den >= sm_count * ratio_num) or (M >= 64 and tiles_32 > sm_count):
        return 64, 64, 4, 2, 1, swizzle_log2, pdl

    # Under-filled mid/small M: prefer zero-reduce single-launch 32x64 (6-stage, 2 CTAs/SM) once grid fills >= 32 CTAs
    if (
        bi != 0
        or cfg.disable_streamk
        or force == 1
        or k_blocks < min_kb
        or tiles_32 * ratio_den >= sm_count * ratio_num
        or (M >= 16 and tiles_32 >= 32)
    ):
        if M <= 128 or tiles_64 * ratio_den < sm_count * ratio_num:
            return 32, 64, 6, 2, 1, swizzle_log2, pdl
        return 64, 64, 4, 2, 1, swizzle_log2, pdl

    # Tiny tile count with sufficient K (e.g. narrow-N M<=64): 64x64 WS-TMA split-K + vectorized ldg128 reduce
    if tiles_64 >= 32:
        target_s = sm_count // tiles_64
    else:
        target_s = (sm_count + tiles_64 - 1) // max(1, tiles_64)
    split_k = max(1, min(max_s, target_s, max(1, k_blocks // 2)))
    if split_k > 1:
        log_stderr(
            f"dense_mxfp8 route=splitk s={split_k} M={M} N={N} K={K} tiles={tiles_64} sm={sm_count}"
        )
        return 64, 64, 4, 2, split_k, swizzle_log2, pdl
    return 32, 64, 6, 2, 1, swizzle_log2, pdl


class DenseSM120(DenseBase):
    """Blackwell (sm_120a / sm_121) dense MXFP8, small-M decode, BSFP8, and BF16 launchers."""

    def _launch_smallm_prequant(
        self,
        x_fp8: torch.Tensor,
        sx_int32: torch.Tensor,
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
    ) -> torch.Tensor:
        dev = x_fp8.device
        m_pad = (M + 3) & ~3
        y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else dummy_u16(dev)
        r_u16 = residual.view(torch.uint16).view(-1) if residual is not None else dummy_u16(dev)
        pdl = dense_pdl_flag(get_tuning_table(12)["families"]["dense_smallm"])
        plan = _plan_smallm_launch(M, N, K, self.sm_count)
        kname = _SMALLM_PREQUANT_KERNELS[plan.variant]

        with device_guard(dev):
            common_args = (
                x_fp8.view(torch.uint8).view(-1),
                raw_flat_i32(sx_int32),
                w_fp8.view(torch.uint8).view(-1),
                raw_flat_i32(sw_int32),
                b_u16,
                r_u16,
                y.view(torch.uint16).view(-1),
                M,
                N,
                K,
                m_pad,
                has_bias,
                has_res,
                act_code,
            )
            if plan.variant.startswith("m8"):
                get_kernel(kname, 12)(*common_args, plan.grid_x, pdl)
            else:
                get_kernel(kname, 12)(*common_args, plan.grid_x, plan.grid_y, pdl)
        return y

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
    ) -> torch.Tensor:
        dev = x.device
        y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else dummy_u16(dev)
        r_u16 = residual.view(torch.uint16).view(-1) if residual is not None else dummy_u16(dev)
        pdl = dense_pdl_flag(get_tuning_table(12)["families"]["dense_smallm"])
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

        if (
            M >= 256
            and (N & 127) == 0
            and k_blocks >= 1
            and (sx_stride & 3) == 0
            and (sw_stride & 3) == 0
            and force <= 1
            and x_fp8.is_contiguous()
            and w_fp8.is_contiguous()
            and (x_fp8.data_ptr() & 15) == 0
            and (w_fp8.data_ptr() & 15) == 0
            and (sx_flat.data_ptr() & 15) == 0
            and (sw_flat.data_ptr() & 15) == 0
        ):
            tiles_128 = ((M + 127) // 128) * (N // 128)
            sk_ok = (bi == 0) and (not cfg.disable_streamk) and (force != 1)
            min_kb_sk = 8 if M >= 1024 else 16
            max_s = int(fam_cfg["splitk_max_s"])
            under_k = (
                min(max_s, self.sm_count // max(1, tiles_128), k_blocks // 4)
                if (sk_ok and k_blocks >= min_kb_sk)
                else 1
            )
            eff_tiles_128 = tiles_128 * max(1, under_k)
            ratio_num = int(fam_cfg["splitk_tile_ratio_num"])
            ratio_den = max(1, int(fam_cfg["splitk_tile_ratio_den"]))
            if eff_tiles_128 * ratio_den >= self.sm_count * ratio_num:
                swizzle_log2 = max(0, int(fam_cfg.get("raster_swizzle_log2", 0)))
                pdl = dense_pdl_flag(fam_cfg)
                if tiles_128 < self.sm_count and sk_ok and k_blocks >= min_kb_sk and under_k >= 2:
                    dp_tiles, sk_tiles, grid_x = 0, tiles_128, tiles_128 * under_k
                else:
                    dp_tiles, sk_tiles, grid_x = plan_hybrid_sk(
                        tiles_128, k_blocks, self.sm_count, bi, not sk_ok
                    )
                with device_guard(dev):
                    if sk_tiles > 0:
                        partials = alloc_workspace(grid_x * 65536, dev).view(torch.float32)
                        flags = streamk_flags_i32(dev, grid_x)
                    else:
                        partials = dummy_f32(dev)
                        flags = dummy_i32(dev)
                    get_kernel("dense_bsfp8_128x128_sm120", 12)(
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
                red_ctas = min(max(1, (M * N + 255) // 256), self.sm_count * 16)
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
        dev = x_fp8.device
        if M == 0 or N == 0:
            return torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        if K == 0:
            return _zero_k_dense_bf16(M, N, dev, bias, residual, act_code)

        x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
        w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()

        if select_dense_family(M, N, K, bf16x=False, quantized=False, ctx=self.ctx) == "sm120.smallm":
            return self._launch_smallm_prequant(
                x_c, sx_int32, w_c, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K
            )

        m_pad = (M + 3) & ~3
        y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else dummy_u16(dev)
        r_u16 = residual.view(torch.uint16).view(-1) if residual is not None else dummy_u16(dev)

        tm, tn, _, _, split_k, swizzle_log2, pdl = plan_mxfp8_dense(M, N, K, self.ctx)

        with device_guard(dev):
            if split_k == 1:
                tiles_m = (M + tm - 1) // tm
                tiles_n = N // tn
                if tm in (256, 128) and tn == 128:
                    cfg = get_config()
                    fam_cfg = get_tuning_table(12)["families"]["dense_mxfp8"]
                    bi, force = resolve_force_and_bi(
                        fam_cfg, force_override=parse_force_ksplit(), arch_major=12
                    )
                    dp_tiles, sk_tiles, grid_x = plan_hybrid_sk(
                        tiles_m * tiles_n, K // 128, self.sm_count, bi, cfg.disable_streamk or (force == 1)
                    )
                    if tm == 256:
                        kname = "dense_mxfp8_bf16_256x128_sm120"
                        slot_bytes = 131072
                    else:
                        kname = "dense_mxfp8_bf16_sm120"
                        slot_bytes = 65536
                    if sk_tiles > 0:
                        partials = alloc_workspace(grid_x * slot_bytes, dev).view(torch.float32)
                        flags = streamk_flags_i32(dev, grid_x)
                    else:
                        partials = dummy_f32(dev)
                        flags = dummy_i32(dev)
                    get_kernel(kname, 12)(
                        x_c.view(torch.uint8).view(M, K),
                        w_c.view(torch.uint8).view(N, K),
                        raw_flat_i32(sx_int32),
                        raw_flat_i32(sw_int32),
                        b_u16,
                        r_u16,
                        y.view(torch.uint16).view(-1),
                        partials,
                        flags,
                        M,
                        N,
                        K,
                        m_pad,
                        has_bias,
                        has_res,
                        act_code,
                        swizzle_log2,
                        dp_tiles,
                        sk_tiles,
                        grid_x,
                        pdl,
                    )
                else:
                    grid_x = tiles_m * tiles_n
                    if tm == 128 and tn == 64:
                        kname = "dense_mxfp8_bf16_128x64_sm120"
                    elif tm == 64 and tn == 64:
                        kname = "dense_mxfp8_bf16_64x64_sm120"
                    else:
                        kname = "dense_mxfp8_bf16_32x64_sm120"
                    get_kernel(kname, 12)(
                        x_c.view(torch.uint8).view(M, K),
                        w_c.view(torch.uint8).view(N, K),
                        raw_flat_i32(sx_int32),
                        raw_flat_i32(sw_int32),
                        b_u16,
                        r_u16,
                        y.view(torch.uint16).view(-1),
                        M,
                        N,
                        K,
                        m_pad,
                        has_bias,
                        has_res,
                        act_code,
                        swizzle_log2,
                        grid_x,
                        pdl,
                    )
            else:
                tiles_m = (M + 63) // 64
                tiles_n = N // 64
                grid_x = tiles_m * tiles_n
                partials = alloc_workspace(split_k * M * N * 4, dev).view(torch.float32)
                get_kernel("dense_mxfp8_splitk_sm120", 12)(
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
                elems_per_thread = 8 if (N % 8 == 0) else (2 if (N % 2 == 0) else 1)
                red_work = (M * N + elems_per_thread - 1) // elems_per_thread
                red_ctas = min(max(1, (red_work + 255) // 256), self.sm_count * 16)
                get_kernel("dense_splitk_reduce_bf16_sm120", 12)(
                    partials,
                    b_u16,
                    r_u16,
                    y.view(torch.uint16).view(-1),
                    M,
                    N,
                    split_k,
                    has_bias,
                    has_res,
                    act_code,
                    red_ctas,
                    pdl,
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

        w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        x_vec16 = (x.data_ptr() % 16 == 0)
        if x_vec16 and select_dense_family(M, N, K, bf16x=True, quantized=False, ctx=self.ctx) == "sm120.smallm":
            return self._launch_smallm_bf16x(
                x, w_c, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K
            )

        # Quantize x (enforces 8B alignment contract via quantize_1x32_packed), then run linear_mxfp8_raw.
        x_q, sx = quantize_1x32_packed(x, True)
        return self.linear_mxfp8_raw(
            x_q, w_c, sx, sw_int32, bias, residual, has_bias, has_res, act_code, M, N, K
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
        xq = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=dev)
        sq_km = torch.empty((kb_out, m_pad), dtype=torch.int32, device=dev)

        x_c = x_fp8 if x_fp8.is_contiguous() else x_fp8.contiguous()
        w_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
        b_u16 = bias.view(torch.uint16).view(-1) if bias is not None else dummy_u16(dev)

        tm, tn, _, _, split_k, swizzle_log2, pdl = plan_mxfp8_dense(M, N, K, self.ctx)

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
                    else:
                        partials = dummy_f32(dev)
                        flags = dummy_i32(dev)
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
                        grid_x,
                        pdl,
                    )
                else:
                    grid_x = tiles_m * tiles_n
                    if tm == 128 and tn == 64:
                        kname = "dense_mxfp8_quant_128x64_sm120"
                    elif tm == 64 and tn == 64:
                        kname = "dense_mxfp8_quant_64x64_sm120"
                    else:
                        kname = "dense_mxfp8_quant_32x64_sm120"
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
                tiles_m = (M + 63) // 64
                tiles_n = N // 64
                grid_x = tiles_m * tiles_n
                partials = alloc_workspace(split_k * M * N * 4, dev).view(torch.float32)
                get_kernel("dense_mxfp8_splitk_sm120", 12)(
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
                get_kernel("dense_splitk_reduce_quant_sm120", 12)(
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
            k_blocks_in = int(sx.shape[1])
            if k_blocks_in != K // 128:
                raise RuntimeError(f"sx.size(1) must be K/128; got {k_blocks_in} for K={K}")
            if int(sw.shape[1]) != k_blocks_in:
                raise RuntimeError(f"sw must have same K/128 as sx; got {int(sw.shape[1])}")
            if K == 0:
                return torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
            # check=False avoids host sync so linear_fp8 stays CUDA-Graph capturable.
            sx_use = repack_fp8_act_scales(sx, check=False)
            sw_use = repack_fp8_wgt_scales(sw, check=False)
        else:
            if K == 0:
                return torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
            sx_use = sx
            sw_use = sw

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
