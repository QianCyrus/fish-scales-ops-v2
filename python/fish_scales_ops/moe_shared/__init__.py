"""``fish_scales_ops.moe_shared`` — SM100 Fused Shared Expert inside AOT Persistent MoE (S7 Phase 1).

Public API:
  - MoeSharedExperts
  - supported(format, shared_format=None, arch=None) -> bool
  - prepare_experts(w13, w2, *, format, sw13=None, sw2=None, shared_w13=None,
                    shared_w2=None, shared_sw13=None, shared_sw2=None,
                    shared_format=None) -> MoeSharedExperts
  - layer(hidden, experts, topk_ids, topk_w, *, shared_gate=None,
          num_token_non_padded=None, bias=None, bias_scale=None) -> Tensor
  - transient_bytes(experts, tokens, topk) -> int
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import torch

from .._core.device_ctx import current_device_ctx, device_guard
from .._ops.moe.base import _ROUTER_MAX_TOPK
from .._ops.moe.shared import (
    register_moe_shared_ops,
    resolve_from_logits_row_unique,
    sm100_shared_transient_bytes,
    verify_expert_map_injective,
)
from ..gemm.mxfp8 import _moe_layer_transient_bytes_mxfp8
from ..moe import (
    MoeExperts,
    _aligned_storage,
    _arch_label,
    _arch_major,
    _device_arch,
    prepare_experts as _prepare_routed_experts,
    transient_bytes as _routed_transient_bytes,
)

register_moe_shared_ops()

__all__ = [
    "MoeSharedExperts",
    "supported",
    "prepare_experts",
    "layer",
    "layer_from_logits",
    "topk_build_routing_compact",
    "verify_expert_map_injective",
    "transient_bytes",
]

_MAX_EFFECTIVE_GROUPS = 1024
_PHASE1_FORMATS = ("mxfp8", "mxfp4")


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class MoeSharedExperts:
    kind: str
    arch: int
    num_experts: int
    shared_splits: int
    hidden: int
    inter: int
    shared_inter: int
    w13: torch.Tensor
    sw13: torch.Tensor
    w2: torch.Tensor
    sw2: torch.Tensor
    w13_interleaved: bool
    shared_kind: Optional[str] = None
    shared_w13: Optional[torch.Tensor] = None
    shared_sw13: Optional[torch.Tensor] = None
    shared_w2: Optional[torch.Tensor] = None
    shared_sw2: Optional[torch.Tensor] = None

    def __repr__(self) -> str:
        return (
            f"MoeSharedExperts(kind={self.kind!r}, shared_kind={self.shared_kind!r}, "
            f"arch=sm_{self.arch}, num_experts={self.num_experts}, shared_splits={self.shared_splits}, "
            f"hidden={self.hidden}, inter={self.inter}, shared_inter={self.shared_inter}, "
            f"w13_interleaved={self.w13_interleaved}, w13={tuple(self.w13.shape)} {self.w13.dtype})"
        )


def supported(format: str, shared_format: Optional[str] = None, arch=None) -> bool:
    """Return True if SM100 fused shared-expert MoE supports (format, shared_format) on arch."""
    try:
        if not isinstance(format, str):
            return False
        fmt = format.strip().lower()
        if fmt not in _PHASE1_FORMATS:
            return False
        sfmt = fmt if shared_format is None else (shared_format.strip().lower() if isinstance(shared_format, str) else "")
        if sfmt != fmt:
            return False
        major = current_device_ctx().sm_major if arch is None else _arch_major(arch)
        return major == 10
    except Exception:
        return False


def prepare_experts(
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    format: str,
    sw13: Optional[torch.Tensor] = None,
    sw2: Optional[torch.Tensor] = None,
    shared_w13: Optional[torch.Tensor] = None,
    shared_w2: Optional[torch.Tensor] = None,
    shared_sw13: Optional[torch.Tensor] = None,
    shared_sw2: Optional[torch.Tensor] = None,
    shared_format: Optional[str] = None,
) -> MoeSharedExperts:
    """Prepare routed + optional shared expert weights for SM100 fused MoE serving.

    Phase 1 supports unified virtual experts E..E+S-1 for same-format MXFP8+MXFP8
    and MXFP4+MXFP4 with `I_se = S * I`, `I_se % 128 == 0`, and `E + S <= 1024`.
    When `shared_w13` and `shared_w2` are None, produces a zero-shared handle that
    delegates to `fso.moe.layer` with zero overhead.
    """
    routed = _prepare_routed_experts(w13, w2, format=format, sw13=sw13, sw2=sw2)
    e = routed.num_experts
    h = routed.hidden
    i = routed.inter
    arch = routed.arch
    where = _arch_label(arch)

    if shared_w13 is None and shared_w2 is None:
        if shared_sw13 is not None or shared_sw2 is not None:
            raise ValueError("fso.moe_shared.prepare_experts: shared_sw13/shared_sw2 require shared_w13/shared_w2")
        return MoeSharedExperts(
            kind=routed.kind,
            arch=arch,
            num_experts=e,
            shared_splits=0,
            hidden=h,
            inter=i,
            shared_inter=0,
            w13=routed.w13,
            sw13=routed.sw13,
            w2=routed.w2,
            sw2=routed.sw2,
            w13_interleaved=routed.w13_interleaved,
            shared_kind=None,
        )

    if not isinstance(shared_w13, torch.Tensor) or not isinstance(shared_w2, torch.Tensor):
        raise ValueError("fso.moe_shared.prepare_experts: both shared_w13 and shared_w2 must be CUDA tensors")
    if arch // 10 != 10:
        raise NotImplementedError(
            f"fso.moe_shared.prepare_experts: fused shared expert requires sm_100/sm_103, got {where}"
        )
    if routed.kind not in _PHASE1_FORMATS:
        raise NotImplementedError(
            f"fso.moe_shared.prepare_experts: format {routed.kind!r} not supported for fused shared expert"
        )
    if not routed.w13_interleaved:
        raise NotImplementedError(
            "fso.moe_shared.prepare_experts: fused shared expert requires interleaved SwiGLU FC1"
        )

    sfmt = routed.kind if shared_format is None else str(shared_format).strip().lower()
    if sfmt != routed.kind:
        raise NotImplementedError(
            f"fso.moe_shared.prepare_experts: mixed format ({routed.kind!r} + {sfmt!r}) "
            f"is Phase 2; Phase 1 supports same-format MXFP8+MXFP8 and MXFP4+MXFP4"
        )

    dev = routed.w13.device
    if shared_w13.device != dev or shared_w2.device != dev:
        raise ValueError(
            f"fso.moe_shared.prepare_experts: shared_w13 ({shared_w13.device}) and shared_w2 ({shared_w2.device}) "
            f"must be on the same CUDA device as routed weights ({dev})"
        )
    if shared_w13.dim() != 2 or shared_w2.dim() != 2:
        raise ValueError(
            f"fso.moe_shared.prepare_experts: shared_w13 must be 2-D [2*I_se, H_w] and shared_w2 [H, I_se_w], "
            f"got {list(shared_w13.shape)} and {list(shared_w2.shape)}"
        )

    is_fp4 = sfmt == "mxfp4"
    want_h_w = (h // 2) if is_fp4 else h
    two_i_se = int(shared_w13.shape[0])
    if two_i_se <= 0 or two_i_se % 2 != 0:
        raise ValueError(f"fso.moe_shared.prepare_experts: shared_w13.shape[0] must be even positive, got {two_i_se}")
    i_se = two_i_se // 2
    want_ise_w = (i_se // 2) if is_fp4 else i_se
    if int(shared_w13.shape[1]) != want_h_w or int(shared_w2.shape[0]) != h or int(shared_w2.shape[1]) != want_ise_w:
        raise ValueError(
            f"fso.moe_shared.prepare_experts ({sfmt}): expected shared_w13 [{2*i_se}, {want_h_w}] and "
            f"shared_w2 [{h}, {want_ise_w}], got {list(shared_w13.shape)} and {list(shared_w2.shape)}"
        )
    if i_se % 128 != 0:
        raise ValueError(f"fso.moe_shared.prepare_experts: I_se ({i_se}) must be a multiple of 128")
    if i_se % i != 0:
        raise NotImplementedError(
            f"fso.moe_shared.prepare_experts: I_se={i_se} is not a multiple of routed I={i} (Phase 2 fallback)"
        )
    s = i_se // i
    if e + s > _MAX_EFFECTIVE_GROUPS:
        raise NotImplementedError(
            f"fso.moe_shared.prepare_experts: E + S = {e} + {s} = {e + s} exceeds {_MAX_EFFECTIVE_GROUPS}"
        )

    with device_guard(dev):
        sw13_c = shared_w13.detach().contiguous()
        sw2_c = shared_w2.detach().contiguous()
        # Split [gate (S*I, H_w); up (S*I, H_w)] into S virtual experts [S, 2*I, H_w]
        w13_se_3d = torch.cat(
            [sw13_c[:i_se].view(s, i, want_h_w), sw13_c[i_se:].view(s, i, want_h_w)],
            dim=1,
        ).contiguous()
        w2_se_3d = sw2_c.view(h, s, i // 2 if is_fp4 else i).permute(1, 0, 2).contiguous()

        s13_se_3d = None
        s2_se_3d = None
        if shared_sw13 is not None or shared_sw2 is not None:
            if not isinstance(shared_sw13, torch.Tensor) or not isinstance(shared_sw2, torch.Tensor):
                raise ValueError("fso.moe_shared.prepare_experts: provide both shared_sw13 and shared_sw2, or neither")
            want_s13 = (2 * i_se, h // 32)
            want_s2 = (h, i_se // 32)
            if tuple(shared_sw13.shape) != want_s13 or tuple(shared_sw2.shape) != want_s2:
                raise ValueError(
                    f"fso.moe_shared.prepare_experts: expected shared_sw13 {list(want_s13)} and "
                    f"shared_sw2 {list(want_s2)}, got {list(shared_sw13.shape)} and {list(shared_sw2.shape)}"
                )
            ss13_c = shared_sw13.detach().contiguous()
            ss2_c = shared_sw2.detach().contiguous()
            s13_se_3d = torch.cat(
                [ss13_c[:i_se].view(s, i, h // 32), ss13_c[i_se:].view(s, i, h // 32)],
                dim=1,
            ).contiguous()
            s2_se_3d = ss2_c.view(h, s, i // 32).permute(1, 0, 2).contiguous()

        se_prep = _prepare_routed_experts(w13_se_3d, w2_se_3d, format=sfmt, sw13=s13_se_3d, sw2=s2_se_3d)
        w13_all = _aligned_storage(torch.cat([routed.w13, se_prep.w13], dim=0).contiguous())
        sw13_all = _aligned_storage(torch.cat([routed.sw13, se_prep.sw13], dim=0).contiguous())
        w2_all = _aligned_storage(torch.cat([routed.w2, se_prep.w2], dim=0).contiguous())
        sw2_all = _aligned_storage(torch.cat([routed.sw2, se_prep.sw2], dim=0).contiguous())

    return MoeSharedExperts(
        kind=routed.kind,
        arch=arch,
        num_experts=e,
        shared_splits=s,
        hidden=h,
        inter=i,
        shared_inter=i_se,
        w13=w13_all,
        sw13=sw13_all,
        w2=w2_all,
        sw2=sw2_all,
        w13_interleaved=routed.w13_interleaved,
        shared_kind=sfmt,
    )


def _unpack_experts(experts: MoeSharedExperts | MoeExperts, fn_name: str):
    if isinstance(experts, MoeSharedExperts):
        return (
            experts.kind,
            experts.arch,
            experts.num_experts,
            experts.shared_splits,
            experts.hidden,
            experts.inter,
            experts.w13,
            experts.sw13,
            experts.w2,
            experts.sw2,
            experts.w13_interleaved,
            experts.shared_kind,
            experts.shared_w13,
            experts.shared_sw13,
            experts.shared_w2,
            experts.shared_sw2,
        )
    if isinstance(experts, MoeExperts):
        return (
            experts.kind,
            experts.arch,
            experts.num_experts,
            0,
            experts.hidden,
            experts.inter,
            experts.w13,
            experts.sw13,
            experts.w2,
            experts.sw2,
            experts.w13_interleaved,
            None,
            None,
            None,
            None,
            None,
        )
    raise TypeError(
        f"{fn_name}: experts must be MoeSharedExperts or MoeExperts, got {type(experts).__name__}"
    )


def layer(
    hidden: torch.Tensor,
    experts: MoeSharedExperts | MoeExperts,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    shared_gate: Optional[torch.Tensor] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    bias_scale: Optional[torch.Tensor] = None,
    unique_experts_per_token: bool = False,
) -> torch.Tensor:
    """Run routed-only or fused routed+shared MoE layer on SM100/SM103 (`torch.compile` & CUDA Graph safe).

    Pass `unique_experts_per_token=True` ONLY when every token row of `topk_ids` is guaranteed to
    contain strictly unique local expert IDs (e.g. produced by an internal top-k router with no
    many-to-one `expert_map`); this tightens per-expert capacity `m_cap = align_up(M, 4)` so
    `M <= 64` stays on the lightweight `with_tiles=False` (`list_mode=0`) fast path.
    """
    (
        kind, exp_arch, num_experts, shared_splits, exp_hidden, _exp_inter,
        w13, sw13, w2, sw2, w13_interleaved, shared_kind,
        shared_w13, shared_sw13, shared_w2, shared_sw2,
    ) = _unpack_experts(experts, "fso.moe_shared.layer")
    target_dev = hidden.device if isinstance(hidden, torch.Tensor) and hidden.is_cuda else w13.device
    arch = _device_arch(target_dev)
    where = _arch_label(arch)
    if exp_arch // 10 != arch // 10:
        raise ValueError(f"fso.moe_shared.layer: experts prepared on sm_{exp_arch}, running on {where}")
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or hidden.dtype != torch.bfloat16:
        raise ValueError(f"fso.moe_shared.layer ({where}): hidden must be CUDA bf16 [M, H]")
    m = int(hidden.shape[0])
    if int(hidden.shape[1]) != exp_hidden:
        raise ValueError(
            f"fso.moe_shared.layer: hidden width {int(hidden.shape[1])} != experts.hidden {exp_hidden}"
        )
    if not isinstance(topk_ids, torch.Tensor) or topk_ids.dim() != 2 or int(topk_ids.shape[0]) != m:
        raise ValueError(f"fso.moe_shared.layer: topk_ids must be [M={m}, topk]")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"fso.moe_shared.layer: topk_ids must be int32 or int64, got {topk_ids.dtype}")
    if not isinstance(topk_w, torch.Tensor) or tuple(topk_w.shape) != tuple(topk_ids.shape):
        raise ValueError("fso.moe_shared.layer: topk_w must match topk_ids shape")
    dev = hidden.device
    if not (hidden.is_cuda and topk_ids.device == dev and topk_w.device == dev and w13.device == dev):
        raise ValueError(f"fso.moe_shared.layer: all tensors must be on the same CUDA device ({dev})")

    if shared_gate is not None:
        if shared_splits == 0:
            raise ValueError("fso.moe_shared.layer: shared_gate given without prepared shared expert weights")
        if not isinstance(shared_gate, torch.Tensor) or not shared_gate.is_cuda or shared_gate.device != dev:
            raise ValueError(f"fso.moe_shared.layer: shared_gate must be a CUDA tensor on {dev}")
        if shared_gate.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"fso.moe_shared.layer: shared_gate must be fp32 or bf16, got {shared_gate.dtype}")
        if shared_gate.numel() != m or shared_gate.dim() not in (1, 2):
            raise ValueError(f"fso.moe_shared.layer: shared_gate must have shape [{m}] or [{m}, 1]")

    if num_token_non_padded is not None:
        if not isinstance(num_token_non_padded, torch.Tensor) or not num_token_non_padded.is_cuda or num_token_non_padded.device != dev:
            raise ValueError(f"fso.moe_shared.layer: num_token_non_padded must be a CUDA int32[1] tensor on {dev}")
        if num_token_non_padded.dtype != torch.int32 or num_token_non_padded.numel() != 1:
            raise ValueError("fso.moe_shared.layer: num_token_non_padded must be a 1-element int32 tensor")

    if bias is not None:
        if not isinstance(bias, torch.Tensor) or not bias.is_cuda or bias.device != dev:
            raise ValueError(f"fso.moe_shared.layer: bias must be a CUDA bf16 [{m}, {exp_hidden}] tensor on {dev}")
        if bias.dtype != torch.bfloat16 or tuple(bias.shape) != (m, exp_hidden):
            raise ValueError(f"fso.moe_shared.layer: bias must be bf16 [{m}, {exp_hidden}]")
    if bias_scale is not None:
        if bias is None:
            raise ValueError("fso.moe_shared.layer: bias_scale scales bias and requires bias")
        if not isinstance(bias_scale, torch.Tensor) or not bias_scale.is_cuda or bias_scale.device != dev:
            raise ValueError(f"fso.moe_shared.layer: bias_scale must be a CUDA tensor on {dev}")
        if bias_scale.numel() != m:
            raise ValueError(f"fso.moe_shared.layer: bias_scale must have {m} elements")

    return torch.ops.fish_scales_ops_moe.moe_layer_shared(
        hidden,
        w13,
        sw13,
        w2,
        sw2,
        topk_ids,
        topk_w,
        shared_w13,
        shared_sw13,
        shared_w2,
        shared_sw2,
        shared_gate,
        num_token_non_padded,
        bias,
        bias_scale,
        kind,
        shared_kind,
        num_experts,
        shared_splits,
        w13_interleaved,
        bool(unique_experts_per_token),
    )


def layer_from_logits(
    hidden: torch.Tensor,
    experts: MoeSharedExperts | MoeExperts,
    router_logits: torch.Tensor,
    topk: int,
    *,
    renormalize: bool = True,
    with_shared_gate: bool = False,
    shared_gate: Optional[torch.Tensor] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_map: Optional[torch.Tensor] = None,
    expert_map_injective: Optional[bool] = None,
    bias: Optional[torch.Tensor] = None,
    bias_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run SM100 MoE layer directly from `router_logits` using fused TopK + Compact Routing & tight `m_cap`.

    Works for both routed-only (`MoeExperts` or `shared_splits == 0`) and S7 fused shared expert
    (`shared_splits > 0`), eliminating 1 kernel launch and the `topk_ids` HBM roundtrip while
    automatically enabling `m_cap = align_up(M, 4)` whenever `expert_map` is absent or verified injective.
    """
    (
        kind, exp_arch, num_experts, shared_splits, exp_hidden, _exp_inter,
        w13, sw13, w2, sw2, w13_interleaved, _shared_kind,
        shared_w13, shared_sw13, shared_w2, shared_sw2,
    ) = _unpack_experts(experts, "fso.moe_shared.layer_from_logits")
    if shared_w13 is not None or shared_w2 is not None or shared_sw13 is not None or shared_sw2 is not None:
        raise NotImplementedError(
            "fso.moe_shared.layer_from_logits: separate shared weight tensors are planned for Phase 2"
        )
    target_dev = hidden.device if isinstance(hidden, torch.Tensor) and hidden.is_cuda else w13.device
    arch = _device_arch(target_dev)
    where = _arch_label(arch)
    if exp_arch // 10 != arch // 10:
        raise ValueError(f"fso.moe_shared.layer_from_logits: experts prepared on sm_{exp_arch}, running on {where}")
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or hidden.dtype != torch.bfloat16:
        raise ValueError(f"fso.moe_shared.layer_from_logits ({where}): hidden must be CUDA bf16 [M, H]")
    m = int(hidden.shape[0])
    if int(hidden.shape[1]) != exp_hidden:
        raise ValueError(
            f"fso.moe_shared.layer_from_logits: hidden width {int(hidden.shape[1])} != experts.hidden {exp_hidden}"
        )
    if not isinstance(router_logits, torch.Tensor) or router_logits.dim() != 2 or int(router_logits.shape[0]) != m:
        raise ValueError(f"fso.moe_shared.layer_from_logits: router_logits must be [M={m}, E(+1)]")
    if router_logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            f"fso.moe_shared.layer_from_logits: router_logits must be bf16/fp16/fp32, got {router_logits.dtype}"
        )
    dev = hidden.device
    if not (hidden.is_cuda and router_logits.device == dev and w13.device == dev):
        raise ValueError(f"fso.moe_shared.layer_from_logits: all tensors must be on the same CUDA device ({dev})")

    e_global = int(router_logits.shape[1]) - (1 if with_shared_gate else 0)
    if not isinstance(topk, int) or isinstance(topk, bool) or topk < 1 or topk > 16 or topk > e_global:
        raise ValueError(
            f"fso.moe_shared.layer_from_logits: topk must be int in [1, min(16, {e_global})], got {topk!r}"
        )
    if topk > _ROUTER_MAX_TOPK and (e_global > 256 or num_experts > 256 or ((m + 7) // 8) * topk > 2048):
        raise NotImplementedError(
            f"fso.moe_shared.layer_from_logits: topk={topk} > {_ROUTER_MAX_TOPK} requires fused "
            f"SM100 routing (E<=256, num_experts<=256, and ((M+7)//8)*topk<=2048), "
            f"got M={m}, E={e_global}, num_experts={num_experts}"
        )
    if with_shared_gate and shared_gate is not None:
        raise ValueError(
            "fso.moe_shared.layer_from_logits: pass either with_shared_gate=True or shared_gate, not both"
        )
    if with_shared_gate and shared_splits == 0:
        raise ValueError(
            "fso.moe_shared.layer_from_logits: with_shared_gate=True requires prepared shared expert weights"
        )
    if shared_gate is not None:
        if shared_splits == 0:
            raise ValueError("fso.moe_shared.layer_from_logits: shared_gate given without prepared shared expert weights")
        if not isinstance(shared_gate, torch.Tensor) or not shared_gate.is_cuda or shared_gate.device != dev:
            raise ValueError(f"fso.moe_shared.layer_from_logits: shared_gate must be CUDA tensor on {dev}")
        if shared_gate.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"fso.moe_shared.layer_from_logits: shared_gate must be fp32 or bf16")
        if shared_gate.numel() != m or shared_gate.dim() not in (1, 2):
            raise ValueError(f"fso.moe_shared.layer_from_logits: shared_gate must have shape [{m}] or [{m}, 1]")

    if num_token_non_padded is not None:
        if not isinstance(num_token_non_padded, torch.Tensor) or not num_token_non_padded.is_cuda or num_token_non_padded.device != dev:
            raise ValueError(f"fso.moe_shared.layer_from_logits: num_token_non_padded must be CUDA int32[1] on {dev}")
        if num_token_non_padded.dtype != torch.int32 or num_token_non_padded.numel() != 1:
            raise ValueError("fso.moe_shared.layer_from_logits: num_token_non_padded must be 1-element int32 tensor")

    if expert_map is not None:
        if not isinstance(expert_map, torch.Tensor) or not expert_map.is_cuda or expert_map.device != dev:
            raise ValueError(f"fso.moe_shared.layer_from_logits: expert_map must be CUDA int32 tensor on {dev}")
        if expert_map.dtype != torch.int32 or expert_map.numel() < e_global + 1:
            raise ValueError(
                f"fso.moe_shared.layer_from_logits: expert_map must be int32 with >= {e_global + 1} entries"
            )
    elif e_global != num_experts:
        raise ValueError(
            f"fso.moe_shared.layer_from_logits: router_logits width implies E={e_global} != experts.num_experts={num_experts}; "
            "pass expert_map for expert-parallel ranks"
        )

    if bias is not None:
        if not isinstance(bias, torch.Tensor) or not bias.is_cuda or bias.device != dev:
            raise ValueError(f"fso.moe_shared.layer_from_logits: bias must be CUDA bf16 [{m}, {exp_hidden}] on {dev}")
        if bias.dtype != torch.bfloat16 or tuple(bias.shape) != (m, exp_hidden):
            raise ValueError(f"fso.moe_shared.layer_from_logits: bias must be bf16 [{m}, {exp_hidden}]")
    if bias_scale is not None:
        if bias is None:
            raise ValueError("fso.moe_shared.layer_from_logits: bias_scale scales bias and requires bias")
        if not isinstance(bias_scale, torch.Tensor) or not bias_scale.is_cuda or bias_scale.device != dev:
            raise ValueError(f"fso.moe_shared.layer_from_logits: bias_scale must be CUDA tensor on {dev}")
        if bias_scale.numel() != m:
            raise ValueError(f"fso.moe_shared.layer_from_logits: bias_scale must have {m} elements")

    row_unique = resolve_from_logits_row_unique(expert_map, e_global, num_experts, expert_map_injective)

    return torch.ops.fish_scales_ops_moe.moe_layer_from_logits(
        hidden,
        w13,
        sw13,
        w2,
        sw2,
        router_logits,
        int(topk),
        bool(renormalize),
        bool(with_shared_gate),
        shared_gate,
        num_token_non_padded,
        expert_map,
        bool(row_unique),
        bias,
        bias_scale,
        kind,
        num_experts,
        shared_splits,
        w13_interleaved,
    )


def topk_build_routing_compact(
    logits: torch.Tensor,
    num_groups: int,
    num_blocks: int,
    topk: int,
    *,
    renormalize: bool = True,
    with_slots: bool = False,
    with_tiles: bool = False,
    with_shared_gate: bool = False,
    num_se: int = 0,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_map: Optional[torch.Tensor] = None,
    return_topk_ids: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Standalone fused SM100 Router Top-K + Compact Routing op."""
    if isinstance(logits, torch.Tensor) and logits.dim() == 2:
        m = int(logits.shape[0])
        e_global = int(logits.shape[1]) - (1 if with_shared_gate else 0)
        k = int(topk)
        if _ROUTER_MAX_TOPK < k <= 16 and k <= e_global and (
            e_global > 256 or int(num_groups) > 256 or ((m + 7) // 8) * k > 2048
        ):
            raise NotImplementedError(
                f"fso.moe_shared.topk_build_routing_compact: topk={k} > {_ROUTER_MAX_TOPK} requires fused "
                f"SM100 routing (E<=256, num_groups<=256, and ((M+7)//8)*topk<=2048), "
                f"got M={m}, E={e_global}, num_groups={int(num_groups)}"
            )
    return torch.ops.fish_scales_ops_moe.moe_topk_build_routing_compact(
        logits,
        int(num_groups),
        int(num_blocks),
        int(topk),
        bool(renormalize),
        bool(with_slots),
        bool(with_tiles),
        bool(with_shared_gate),
        int(num_se),
        num_token_non_padded,
        expert_map,
        bool(return_topk_ids),
    )


def transient_bytes(
    experts: MoeSharedExperts | MoeExperts,
    tokens: int,
    topk: int,
    *,
    unique_experts_per_token: bool = False,
) -> int:
    """Upper bound in bytes on transient GPU allocations made by `fso.moe_shared.layer`."""
    (
        kind, exp_arch, num_experts, shared_splits, exp_hidden, exp_inter,
        w13, sw13, w2, sw2, w13_interleaved, *_rest,
    ) = _unpack_experts(experts, "fso.moe_shared.transient_bytes")
    for name, v in (("tokens", tokens), ("topk", topk)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise ValueError(f"fso.moe_shared.transient_bytes: {name} must be non-negative int, got {v!r}")
    if tokens == 0:
        return 0
    if topk < 1:
        raise ValueError(f"fso.moe_shared.transient_bytes: topk must be >= 1, got {topk}")
    if shared_splits == 0:
        if unique_experts_per_token and kind in ("mxfp8", "mxfp4"):
            target_dev = w13.device if w13.is_cuda else None
            with device_guard(target_dev):
                return _moe_layer_transient_bytes_mxfp8(
                    tokens, num_experts, topk, exp_hidden, exp_inter,
                    w13_interleaved=w13_interleaved,
                    fused_combine=False,
                    fp4_weights=(kind == "mxfp4"),
                    unique_experts_per_token=True,
                )
        routed_handle = MoeExperts(
            kind, exp_arch, num_experts, exp_hidden, exp_inter,
            w13, sw13, w2, sw2, w13_interleaved,
        )
        return _routed_transient_bytes(routed_handle, tokens, topk)
    ctx = current_device_ctx(w13.device if w13.is_cuda else None)
    return sm100_shared_transient_bytes(
        tokens, num_experts, shared_splits, topk, exp_hidden, exp_inter,
        w13_interleaved=w13_interleaved,
        fp4_weights=(kind == "mxfp4"),
        sm_count=max(1, ctx.sm_count),
        unique_experts_per_token=bool(unique_experts_per_token),
    )
