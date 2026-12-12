"""Composable capability protocols and shared Blackwell compact-routing mixin for MoE backends."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch

from ..._core.config import get_config
from ..._core.device_ctx import device_guard
from .base import (
    _COMPACT_ROWS,
    _COMPACT_TILE_MAX_BLOCKS,
    _COMPACT_TILE_ROWS,
    _INT32_MAX,
    _MAX_PROBLEM_SHAPES,
    _given,
    _pack_ps_args,
    _validate_compact_common,
)


@runtime_checkable
class CompactRouting(Protocol):
    """Blackwell (sm_100 / sm_120) compact-slab routing & grouped MXFP8 GEMM capability."""

    def swiglu_available(self, n_w: int, k: int) -> bool: ...

    def build_routing_compact(
        self,
        topk_ids: torch.Tensor,
        num_groups: int,
        num_blocks: int,
        with_slots: bool = False,
        with_row_map: bool = False,
        topk_w: torch.Tensor | None = None,
        problem_shapes_nk=(),
        ptr_bases=None,
        ptr_strides=(),
        with_tiles: bool = False,
    ) -> tuple[torch.Tensor, ...]: ...

    def linear_mxfp8_grouped_masked(self, *args, **kwargs) -> torch.Tensor: ...

    def linear_mxfp8_grouped_masked_swiglu(self, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]: ...

    def linear_mxfp8_grouped_compact(self, *args, **kwargs) -> None: ...

    def linear_mxfp8_grouped_compact_swiglu(self, *args, **kwargs) -> None: ...


@runtime_checkable
class SortedRouting(Protocol):
    """Hopper (sm_90) sorted-contiguous & masked grouped FP8 GEMM capability."""

    def linear_fp8_grouped_masked(self, a_fp8, w_fp8, sa, sw, masked_m, expected_m: int): ...

    def linear_fp8_grouped_contiguous(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m: int, expected_m: int, out=None): ...

    def linear_fp8_grouped_contiguous_2wg(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m: int, expected_m: int): ...

    def linear_fp8_grouped_contiguous_swapab(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n: int, expected_m: int, out=None): ...

    def linear_fp8_grouped_contiguous_swapab_pair(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n: int, expected_m: int): ...

    def linear_fp8_grouped_contiguous_swapab_swiglu(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_n: int, expected_m: int): ...

    def linear_fp8_grouped_contiguous_swiglu(self, a_fp8, w_fp8, sa, sw, sorted_expert_ids, block_m: int, expected_m: int): ...


@runtime_checkable
class SlotRouting(Protocol):
    """SM100/SM103 slot-scheduled & fused FC1+FC2 compact grouped GEMM capability."""

    def slot_possible(
        self,
        m_cap: int,
        n_w: int,
        k: int,
        num_groups: int,
        max_active_groups: int,
        fused_swiglu: bool,
        compact: bool,
        expected_m: int,
    ) -> bool: ...

    def problem_shapes_consumed(
        self,
        m_cap: int,
        n_w: int,
        k: int,
        num_groups: int,
        max_active_groups: int,
        fused_swiglu: bool,
        compact: bool,
        expected_m: int,
    ) -> bool: ...

    def linear_mxfp8_grouped_compact_fc1_fc2(self, *args, **kwargs) -> None: ...


@runtime_checkable
class SharedExpert(Protocol):
    """SM100/SM103 fused routed + shared-expert layer capability."""

    supports_shared_expert: bool

    def run_combine_shared(self, *args, **kwargs) -> torch.Tensor: ...

    def topk_build_routing_compact(self, *args, **kwargs) -> tuple[torch.Tensor, ...]: ...


SharedExpertCapable = SharedExpert


@runtime_checkable
class FusedCombine(Protocol):
    """SM120/SM121 fused FC2 + MoE weighted-combine grouped GEMM capability."""

    def linear_mxfp8_grouped_masked_combine(self, *args, **kwargs) -> torch.Tensor: ...

    def linear_mxfp8_grouped_compact_combine(self, *args, **kwargs) -> None: ...


class CompactRoutingMixin:
    """Shared Blackwell (sm_100 + sm_120) compact-routing launcher & MXFP8 validators.

    Mixed ONLY into architectures that genuinely support Blackwell compact routing
    (`MoESM100` and `MoESM120`), keeping `MoEBase` free of Blackwell-only stubs.
    """

    def _run_build_routing_compact(
        self,
        topk_ids: torch.Tensor,
        num_groups: int,
        num_blocks: int,
        with_slots: bool = False,
        with_row_map: bool = False,
        topk_w: torch.Tensor | None = None,
        problem_shapes_nk=(),
        ptr_bases=None,
        ptr_strides=(),
        with_tiles: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        M = int(topk_ids.shape[0])
        topk = int(topk_ids.shape[1])
        pairs = M * topk
        if pairs > (1 << 30):
            raise RuntimeError(f"moe_build_routing_compact: M * topk = {pairs} routed pairs is too many")
        bound = max(1, (pairs + 127 * min(num_groups, pairs)) // _COMPACT_ROWS)
        if num_blocks < bound:
            raise RuntimeError(
                f"moe_build_routing_compact: num_blocks = {num_blocks} is below the bound {bound} "
                f"for M * topk = {pairs} and num_groups = {num_groups}; "
                f"pass max(1, (M*topk + 127*min(G, M*topk)) // 128)"
            )
        if num_blocks * _COMPACT_ROWS > _INT32_MAX:
            raise RuntimeError("num_blocks * 128 must fit int32 rows")

        tiles_cap = max(1, (pairs + 63 * min(num_groups, pairs)) // _COMPACT_TILE_ROWS)
        if with_tiles:
            if not with_slots:
                raise RuntimeError("moe_build_routing_compact: with_tiles needs with_slots")
            if num_blocks > _COMPACT_TILE_MAX_BLOCKS:
                raise RuntimeError(
                    f"moe_build_routing_compact: with_tiles packs a 128-row block index into 13 bits, "
                    f"so num_blocks must be at most {_COMPACT_TILE_MAX_BLOCKS}, got {num_blocks}"
                )

        num_ps, ps_vals = _pack_ps_args(problem_shapes_nk)
        p_bases_list = list(ptr_bases) if ptr_bases is not None else []
        p_strides_list = [int(s) for s in ptr_strides]
        want_ptrs = len(p_bases_list) > 0
        pb_vals = [0] * (_MAX_PROBLEM_SHAPES * 3)
        st_vals = [0] * (_MAX_PROBLEM_SHAPES * 3)
        if want_ptrs:
            if len(p_bases_list) != 3 * num_ps:
                raise RuntimeError(
                    f"ptr_bases must hold 3 tensors per problem_shapes_nk pair: expected {3 * num_ps}, "
                    f"got {len(p_bases_list)}"
                )
            if len(p_strides_list) != 3 * num_ps:
                raise RuntimeError(
                    f"ptr_strides must hold 3 byte strides per pair: expected {3 * num_ps}, "
                    f"got {len(p_strides_list)}"
                )
            for p in range(num_ps):
                for j in range(3):
                    idx = 3 * p + j
                    t = p_bases_list[idx]
                    if not isinstance(t, torch.Tensor):
                        raise RuntimeError(f"ptr_bases[{idx}] is undefined")
                    s = p_strides_list[idx]
                    if s < 0:
                        raise RuntimeError(f"ptr_strides[{idx}] = {s} must be non-negative")
                    pb_vals[idx] = int(t.data_ptr())
                    st_vals[idx] = s if j == 1 else (s * _COMPACT_ROWS)
        else:
            if len(p_strides_list) > 0:
                raise RuntimeError("ptr_strides given without ptr_bases")

        want_w = topk_w is not None and topk_w.numel() > 0
        if want_w:
            if not (topk_w.is_cuda and topk_w.dtype == torch.float32 and topk_w.is_contiguous()):
                raise RuntimeError("topk_w must be a contiguous CUDA fp32 tensor")
            if topk_w.numel() != pairs:
                raise RuntimeError("topk_w must have M * topk entries, matching topk_ids")

        G = int(num_groups)
        rows = int(num_blocks) * _COMPACT_ROWS
        dev = topk_ids.device
        if want_w and topk_w.device != dev:
            raise RuntimeError(f"moe_build_routing_compact: topk_w must be on {dev}")

        masked_m = torch.empty((G,), dtype=torch.int32, device=dev)
        blk0 = torch.empty((G + 1,), dtype=torch.int32, device=dev)
        slot_of_flat = torch.empty((pairs,), dtype=torch.int32, device=dev)
        slot_to_expert = torch.empty((G if with_slots else 0,), dtype=torch.int32, device=dev)
        problem_shapes = torch.empty((num_ps, G, 3), dtype=torch.int32, device=dev)
        ptr_arrays = torch.empty((num_ps if want_ptrs else 0, 3, G), dtype=torch.int64, device=dev)
        row_map = torch.empty((rows if with_row_map else 0,), dtype=torch.int32, device=dev)
        weight_of_slot = torch.empty((rows if want_w else 0,), dtype=torch.float32, device=dev)
        sched_len = self._compact_sched_len(G, num_blocks, with_tiles) if with_slots else 0
        slot_sched = torch.empty((sched_len,), dtype=torch.int32, device=dev)
        slot_tiles = torch.empty((tiles_cap + 1 if with_tiles else 0,), dtype=torch.int32, device=dev)

        ids_arg = topk_ids.reshape(-1) if pairs > 0 else blk0
        sof_arg = slot_of_flat if pairs > 0 else blk0
        ste_arg = slot_to_expert if with_slots else blk0
        sched_arg = slot_sched if with_slots else blk0
        ps_arg = problem_shapes.reshape(-1) if num_ps > 0 else blk0
        rm_arg = row_map if with_row_map else blk0
        tiles_arg = slot_tiles if with_tiles else blk0
        dummy_f32 = blk0.view(torch.float32)
        tw_arg = topk_w.reshape(-1) if want_w else dummy_f32
        wos_arg = weight_of_slot if want_w else dummy_f32
        ptrs_arg = ptr_arrays.reshape(-1) if want_ptrs else blk0[:2].view(torch.int64)
        pdl = self._pdl_flag()

        forced_path = get_config().routing_compact_path or ""
        can_small = (pairs <= 128) and (G <= 256) and (not want_ptrs) and (not with_tiles)
        use_small = can_small and (forced_path == "" or forced_path == "small")

        with device_guard(dev):
            if use_small:
                self._kernel(f"moe_build_routing_compact_small_{self.arch_sfx}")(
                    ids_arg,
                    tw_arg,
                    masked_m,
                    blk0,
                    sof_arg,
                    ste_arg,
                    sched_arg,
                    ps_arg,
                    rm_arg,
                    wos_arg,
                    pairs,
                    max(1, topk),
                    G,
                    1 if with_slots else 0,
                    1 if with_row_map else 0,
                    1 if want_w else 0,
                    num_ps,
                    *ps_vals,
                    pdl,
                )
            else:
                kern_name = self._compact_kernel_name(pairs, G, forced_path)
                self._kernel(kern_name)(
                    ids_arg,
                    tw_arg,
                    masked_m,
                    blk0,
                    sof_arg,
                    ste_arg,
                    sched_arg,
                    ps_arg,
                    ptrs_arg,
                    rm_arg,
                    wos_arg,
                    tiles_arg,
                    pairs,
                    max(1, topk),
                    G,
                    tiles_cap if with_tiles else 0,
                    1 if with_slots else 0,
                    1 if with_row_map else 0,
                    1 if want_w else 0,
                    1 if want_ptrs else 0,
                    1 if with_tiles else 0,
                    num_ps,
                    *ps_vals,
                    *pb_vals,
                    *st_vals,
                    pdl,
                )

        return (
            masked_m,
            blk0,
            slot_of_flat,
            slot_to_expert,
            problem_shapes,
            ptr_arrays,
            row_map,
            weight_of_slot,
            slot_sched,
            slot_tiles,
        )

    def _validate_masked_extras(
        self,
        op: str,
        G: int,
        slot_to_expert: torch.Tensor | None,
        problem_shapes: torch.Tensor | None,
    ) -> None:
        if _given(slot_to_expert):
            if not (
                slot_to_expert.is_cuda and slot_to_expert.dtype == torch.int32
                and slot_to_expert.is_contiguous() and slot_to_expert.numel() == G
            ):
                raise RuntimeError(f"{op}: slot_to_expert must be contiguous CUDA int32 [G]")
        if _given(problem_shapes):
            if not (
                problem_shapes.is_cuda and problem_shapes.dtype == torch.int32
                and problem_shapes.is_contiguous() and tuple(problem_shapes.shape) == (G, 3)
            ):
                raise RuntimeError(f"{op}: problem_shapes must be contiguous CUDA int32 [G, 3]")

    def _validate_compact_bf16(
        self,
        op: str,
        a: torch.Tensor,
        b: torch.Tensor,
        sa: torch.Tensor,
        sb: torch.Tensor,
        masked_m: torch.Tensor,
        blk0: torch.Tensor,
        m_cap: int,
        expected_m: int,
        max_active_groups: int,
        d: torch.Tensor,
    ) -> tuple[int, int, int, int]:
        R, G, N, K, _ = _validate_compact_common(
            op, a, b, sa, sb, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups),
            ctx=self.ctx,
        )
        if not (d.is_cuda and d.dtype == torch.bfloat16 and d.is_contiguous()):
            raise RuntimeError(f"{op}: d must be a contiguous CUDA bf16 tensor")
        if d.numel() != R * N or int(d.shape[-1]) != N:
            raise RuntimeError(f"{op}: d must be [R, N] = [{R}, {N}], got {tuple(d.shape)}")
        if d.device != a.device:
            raise RuntimeError(f"{op}: d must be on {a.device}")
        return R, G, N, K

    def _validate_compact_swiglu(
        self,
        op: str,
        a: torch.Tensor,
        b: torch.Tensor,
        sa: torch.Tensor,
        sb: torch.Tensor,
        masked_m: torch.Tensor,
        blk0: torch.Tensor,
        m_cap: int,
        expected_m: int,
        max_active_groups: int,
        dq: torch.Tensor,
        sd: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        R, G, N, K, _ = _validate_compact_common(
            op, a, b, sa, sb, masked_m, blk0, int(m_cap), int(expected_m), int(max_active_groups),
            ctx=self.ctx,
        )
        inter = N // 2
        if N % 2 != 0 or inter % 128 != 0:
            raise RuntimeError(f"{op}: b must be [G, 2*I, K] with I a multiple of 128, got N = {N}")
        if not (dq.is_cuda and dq.dtype == torch.float8_e4m3fn and dq.is_contiguous()):
            raise RuntimeError(f"{op}: dq must be a contiguous CUDA float8_e4m3fn tensor")
        if dq.numel() != R * inter or int(dq.shape[-1]) != inter:
            raise RuntimeError(f"{op}: dq must be [R, I] = [{R}, {inter}], got {tuple(dq.shape)}")
        if not (sd.is_cuda and sd.dtype == torch.int32 and sd.is_contiguous() and sd.numel() == R * (inter // 128)):
            raise RuntimeError(
                f"{op}: sd must be contiguous CUDA int32 holding R * (I/128) words, got {sd.dtype} {tuple(sd.shape)}"
            )
        if dq.device != a.device or sd.device != a.device:
            raise RuntimeError(f"{op}: dq and sd must be on {a.device}")
        return R, G, N, K, inter


__all__ = [
    "CompactRouting",
    "CompactRoutingMixin",
    "FusedCombine",
    "SharedExpert",
    "SharedExpertCapable",
    "SlotRouting",
    "SortedRouting",
]
