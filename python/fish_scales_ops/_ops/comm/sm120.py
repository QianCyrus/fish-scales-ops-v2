"""SM120 (RTX 5090 / sm_120a) PCIe P2P communication AOT kernel launchers."""
from __future__ import annotations

import torch

from ..._core.device_ctx import device_guard
from ..._core.loader import get_kernel
from .base import CommBase, ptr_to_i64
from .capabilities import (
    CommAllReduceArgs,
    CommAllReduceRMSNormArgs,
    CommMoeCombineArgs,
    CommMoeCombineRMSNormArgs,
    CommSelftestArgs,
)


class CommSM120(CommBase):
    """SM120 push-only CUDA IPC P2P collective and fused MoE combine backend."""

    __slots__ = ()

    def _launch_selftest(self, args: CommSelftestArgs) -> list[int]:
        fn = get_kernel("p2p_selftest_sm120", 12)
        with device_guard(args.device):
            status = torch.empty((4,), dtype=torch.int32, device=args.device)
            fn(
                status,
                ptr_to_i64(args.local_selftest),
                ptr_to_i64(args.peer_selftest),
                int(args.rank),
                int(args.timeout_ns),
            )
            torch.cuda.current_stream(args.device).synchronize()
            return status.cpu().tolist()

    def _launch_allreduce(self, args: CommAllReduceArgs) -> None:
        r = args.ring
        fn = get_kernel("p2p_allreduce_sm120", 12)
        with device_guard(args.x.device):
            fn(
                args.x.view(-1).view(torch.int64),
                args.out.view(-1).view(torch.int64),
                r.local_buf,
                r.peer_buf,
                r.local_flags,
                r.peer_flags,
                r.local_epochs,
                args.M,
                args.H,
                r.slot_hidden,
                r.stage_rows,
                r.slot_rows_per_cta,
                r.slot_mask,
                r.flag_stride,
                r.rank,
                r.reduce_mode,
                r.grid_x,
                r.pdl,
                r.sync_mode,
                r.max_spin,
            )

    def _launch_allreduce_rmsnorm(self, args: CommAllReduceRMSNormArgs) -> None:
        r = args.ring
        fn = get_kernel("p2p_allreduce_rmsnorm_sm120", 12)
        with device_guard(args.x.device):
            fn(
                args.x.view(-1).view(torch.int64),
                args.residual.view(-1).view(torch.int64),
                args.norm_weight.view(-1).view(torch.int64),
                args.norm_out.view(-1).view(torch.int64),
                args.res_out.view(-1).view(torch.int64),
                r.local_buf,
                r.peer_buf,
                r.local_flags,
                r.peer_flags,
                r.local_epochs,
                args.M,
                args.H,
                r.slot_hidden,
                r.stage_rows,
                r.slot_rows_per_cta,
                r.slot_mask,
                r.flag_stride,
                r.rank,
                r.reduce_mode,
                args.norm_eps,
                args.norm_weight_offset,
                r.grid_x,
                r.pdl,
                r.sync_mode,
                r.max_spin,
            )

    def _launch_moe_combine(self, args: CommMoeCombineArgs) -> None:
        r = args.ring
        fn = get_kernel("moe_combine_p2p_sm120", 12)
        with device_guard(args.device):
            fn(
                args.dn_i64,
                args.slot_of_flat_1d,
                args.topk_w_1d,
                args.out_i64,
                args.bias_i64,
                args.bscale_arg,
                r.local_buf,
                r.peer_buf,
                r.local_flags,
                r.peer_flags,
                r.local_epochs,
                args.M,
                args.topk,
                args.H,
                r.slot_hidden,
                args.has_bias_i,
                args.has_bias_scale_i,
                args.bias_after_reduce_i,
                r.stage_rows,
                r.slot_rows_per_cta,
                r.slot_mask,
                r.flag_stride,
                r.rank,
                r.reduce_mode,
                r.grid_x,
                r.pdl,
                r.sync_mode,
                r.max_spin,
            )

    def _launch_moe_combine_rmsnorm(self, args: CommMoeCombineRMSNormArgs) -> None:
        r = args.ring
        fn = get_kernel("moe_combine_p2p_rmsnorm_sm120", 12)
        with device_guard(args.device):
            fn(
                args.dn_i64,
                args.slot_of_flat_1d,
                args.topk_w_1d,
                args.bias_i64,
                args.bscale_arg,
                args.residual_i64,
                args.norm_weight_i64,
                args.norm_out_i64,
                args.res_out_i64,
                r.local_buf,
                r.peer_buf,
                r.local_flags,
                r.peer_flags,
                r.local_epochs,
                args.M,
                args.topk,
                args.H,
                r.slot_hidden,
                args.has_bias_i,
                args.has_bias_scale_i,
                args.bias_after_reduce_i,
                r.stage_rows,
                r.slot_rows_per_cta,
                r.slot_mask,
                r.flag_stride,
                r.rank,
                r.reduce_mode,
                args.norm_eps,
                args.norm_weight_offset,
                r.grid_x,
                r.pdl,
                r.sync_mode,
                r.max_spin,
            )
