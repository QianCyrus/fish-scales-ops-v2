"""Isolated sm_120 (RTX 5090) dense MXFP8 / MXFP4 / Block-FP8 / BF16 launcher & router."""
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
    _packed_scale_matrix,
    _sk_lower_hull_atoms,
    _sk_uniform_merges,
    _validate_mxfp8_scales,
    _zero_k_dense_bf16,
    decode_sk_cta_range,
    plan_hybrid_sk,
    plan_sk_boundary_split,
)
from .sm120_plan import (
    _NORM_ROUTE_N,
    _mxfp4_tiles,
    _plan_mxfp4,
    _plan_sm120_dense_cached,
    plan_bsfp8_tma_dense,
    plan_mxfp8_dense,
    plan_sm120_dense,
    select_dense_norm_route_sm120,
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
