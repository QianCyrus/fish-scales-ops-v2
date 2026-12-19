"""SM120 pure-Python route planners for MXFP8, MXFP4, Norm-Linear, and BSFP8."""
from __future__ import annotations
from ..._core.config import get_config, log_stderr
from ..._core.device_ctx import DeviceContext
from ..._core.loader import get_tuning_table
from ..._core.plan import (
    LaunchPlan,
    WorkspaceSpec,
    ZERO_WORKSPACE,
    cached_planner,
    epilogue_label,
)
from ..._core.routing import resolve_force_and_bi, select_dense_family
from .base import (
    _plan_smallm_launch,
    _sm120_smallm_rules_cached,
    compute_split_k,
    dense_pdl_flag,
    parse_force_ksplit,
)
from .sm120_sk import (
    _BSFP8_DP_KERNELS,
    _BSFP8_SPLITK_KERNELS,
    _MXFP4_BF16_KERNELS,
    _MXFP8_DP_BF16_KERNELS,
    _MXFP8_DP_QUANT_KERNELS,
    _MXFP8_SPLITK_KERNELS,
    _SMALLM_BF16X_FP4_KERNELS,
    _SMALLM_BF16X_KERNELS,
    _SMALLM_PREQUANT_FP4_KERNELS,
    _SMALLM_PREQUANT_KERNELS,
    _even_split_k,
    plan_hybrid_sk,
    plan_sk_boundary_split,
)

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
