"""SM100/SM103 (B200 / B300) AOT GDN decode & causal Conv1D launchers."""
from __future__ import annotations

from typing import Optional

import torch

from ..._core.config import get_config
from ..._core.device_ctx import device_guard
from ..._core.loader import get_kernel, get_tuning_table
from .base import GdnBase


def _gdn_pdl_flag() -> int:
    cfg = get_config()
    a_cfg = get_tuning_table(10)["families"]["attention"]
    return 1 if (cfg.pdl_enabled and int(a_cfg.get("pdl_enabled", 1)) != 0) else 0


def _flat_u16_storage(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy 1D uint16 view covering [data_ptr() .. max_accessed_element] for any N-D tensor."""
    if t.numel() == 0 or t.is_contiguous():
        return t.view(torch.uint16).reshape(-1)
    max_off = 0
    for dim_sz, dim_st in zip(t.shape, t.stride()):
        if dim_sz > 1:
            max_off += (int(dim_sz) - 1) * int(dim_st)
    return t.view(torch.uint16).as_strided((max_off + 1,), (1,))


def _flat_u8_storage(t: torch.Tensor) -> torch.Tensor:
    if t.numel() == 0 or t.is_contiguous():
        return t.view(torch.uint8).reshape(-1)
    eb = int(t.element_size())
    max_off = 0
    for dim_sz, dim_st in zip(t.shape, t.stride()):
        if dim_sz > 1:
            max_off += (int(dim_sz) - 1) * int(dim_st)
    nbytes = (max_off + 1) * eb
    return t.view(torch.uint8).as_strided((nbytes,), (1,))


def validate_decode_inputs(
    B: int,
    qkv_dim: int,
    dev: torch.device,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    *,
    z: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    a_col_off: int = 0,
    b_col_off: int = 0,
    z_col_off: int = 0,
    out: Optional[torch.Tensor] = None,
) -> tuple[int, int, int, int, int, int, bool]:
    """Validate all GDN decode arguments (shared by `decode` and atomic `decode_step`).

    Returns `(num_slots, H, HV, V, K, stride_state_slot, fused_rmsnorm)`.
    """
    if a.ndim != 2 or b.ndim != 2 or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError(f"gdn.decode: a/b must be 2D bf16, got a={a.dtype}{tuple(a.shape)} b={b.dtype}{tuple(b.shape)}")
    if a.stride(-1) != 1 or b.stride(-1) != 1:
        raise ValueError("gdn.decode: a/b must be contiguous in last dim")
    if ssm_states.ndim != 4:
        raise ValueError(f"gdn.decode: ssm_states must be 4D [slots, HV, V, K], got {tuple(ssm_states.shape)}")
    if ssm_states.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"gdn.decode: ssm_states must be float32 or bfloat16, got {ssm_states.dtype}")
    if ssm_state_indices.ndim != 1 or ssm_state_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"gdn.decode: ssm_state_indices must be 1D int32/int64, got {ssm_state_indices.dtype} {tuple(ssm_state_indices.shape)}"
        )

    num_slots, HV, V, K = (int(x) for x in ssm_states.shape)
    if V != 128 or K != 128:
        raise ValueError(f"gdn.decode: SM100 AOT kernel requires V==128, K==128; got V={V}, K={K}")
    if int(a.shape[0]) != B or int(b.shape[0]) != B or int(ssm_state_indices.shape[0]) != B:
        raise ValueError("gdn.decode: batch size mismatch across mixed_qkv, a, b, ssm_state_indices")
    if a_col_off < 0 or b_col_off < 0 or z_col_off < 0:
        raise ValueError(
            f"gdn.decode: column offsets must be non-negative, got a={a_col_off}, b={b_col_off}, z={z_col_off}"
        )
    if int(a.shape[1]) < a_col_off + HV or int(b.shape[1]) < b_col_off + HV:
        raise ValueError("gdn.decode: a/b column width smaller than col_off + HV")
    if A_log.ndim != 1 or int(A_log.shape[0]) != HV or A_log.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"gdn.decode: A_log must be 1D [{HV}] fp32/bf16, got {A_log.dtype} {tuple(A_log.shape)}")
    if dt_bias.ndim != 1 or int(dt_bias.shape[0]) != HV or dt_bias.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"gdn.decode: dt_bias must be 1D [{HV}] fp32/bf16, got {dt_bias.dtype} {tuple(dt_bias.shape)}")

    # Validate state inner contiguity & 16-byte alignment for 128-bit streaming LDG/STG.
    if (
        int(ssm_states.stride(3)) != 1
        or int(ssm_states.stride(2)) != K
        or int(ssm_states.stride(1)) != V * K
    ):
        raise ValueError(f"gdn.decode: ssm_states inner dims [HV, V, K] must be contiguous; got strides {ssm_states.stride()}")
    stride_state_slot = int(ssm_states.stride(0))
    if (
        dev.type != "meta"
        and not torch.compiler.is_compiling()
        and not isinstance(ssm_states, torch._subclasses.fake_tensor.FakeTensor)
    ):
        if (ssm_states.data_ptr() % 16) != 0 or ((stride_state_slot * ssm_states.element_size()) % 16) != 0:
            raise ValueError("gdn.decode: ssm_states slots must be 16-byte aligned")

    qk_dim = qkv_dim - HV * V
    if qk_dim <= 0 or qk_dim % (2 * K) != 0:
        raise ValueError(f"gdn.decode: invalid mixed_qkv width {qkv_dim} for HV={HV}, V={V}, K={K}")
    H = qk_dim // (2 * K)
    if H <= 0 or (HV % H) != 0:
        raise ValueError(f"gdn.decode: HV={HV} must be a positive multiple of H={H}")

    fused_rmsnorm = (z is not None) or (norm_weight is not None)
    if fused_rmsnorm:
        if z is None or norm_weight is None:
            raise ValueError("gdn.decode: z and norm_weight must both be provided for fused Gated-RMSNorm")
        if z.dtype != torch.bfloat16 or z.stride(-1) != 1:
            raise ValueError(f"gdn.decode: z must be bf16 contiguous in last dim, got {z.dtype} {tuple(z.shape)}")
        if z.ndim == 3:
            if z_col_off != 0:
                raise ValueError(f"gdn.decode: z_col_off must be 0 when z is 3D, got {z_col_off}")
            if tuple(z.shape) != (B, HV, V):
                raise ValueError(f"gdn.decode: 3D z shape must be {(B, HV, V)}, got {tuple(z.shape)}")
        elif z.ndim == 2:
            if int(z.shape[0]) != B or int(z.shape[1]) < z_col_off + HV * V:
                raise ValueError(
                    f"gdn.decode: 2D z shape {tuple(z.shape)} too small for B={B}, z_col_off={z_col_off}, HV*V={HV * V}"
                )
        else:
            raise ValueError(f"gdn.decode: z must be 2D or 3D, got ndim={z.ndim}")
        if norm_weight.ndim != 1 or int(norm_weight.shape[0]) != V or norm_weight.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"gdn.decode: norm_weight must be 1D [{V}] bf16/fp32, got {norm_weight.dtype} {tuple(norm_weight.shape)}"
            )

    check_tensors = [
        ("a", a), ("b", b), ("A_log", A_log), ("dt_bias", dt_bias),
        ("ssm_states", ssm_states), ("ssm_state_indices", ssm_state_indices),
    ]
    if fused_rmsnorm:
        check_tensors.extend([("z", z), ("norm_weight", norm_weight)])
    for name, t in check_tensors:
        if t.device != dev:
            raise ValueError(f"gdn.decode: {name} is on {t.device}, expected {dev}")

    if out is not None:
        if out.device != dev or out.dtype != torch.bfloat16 or not out.is_contiguous():
            raise ValueError("gdn.decode: out must be contiguous bf16 on same device")
        if out.numel() != B * HV * V:
            raise ValueError(f"gdn.decode: out numel {out.numel()} != {B * HV * V}")

    return num_slots, H, HV, V, K, stride_state_slot, fused_rmsnorm


class GdnSM100(GdnBase):
    """SM100/SM103 CuTe-DSL AOT Gated Delta Network decode & Conv1D backend."""

    __slots__ = ()

    def decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        scale: float,
        *,
        z: Optional[torch.Tensor] = None,
        norm_weight: Optional[torch.Tensor] = None,
        norm_eps: float = 1e-6,
        use_qk_l2norm: bool = True,
        a_col_off: int = 0,
        b_col_off: int = 0,
        z_col_off: int = 0,
        pad_slot_id: int = -1,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mixed_qkv.ndim != 2 or mixed_qkv.dtype != torch.bfloat16:
            raise ValueError(f"gdn.decode: mixed_qkv must be 2D bf16, got {mixed_qkv.dtype} {tuple(mixed_qkv.shape)}")
        if mixed_qkv.stride(-1) != 1:
            raise ValueError("gdn.decode: mixed_qkv must be contiguous in last dim")

        B = int(mixed_qkv.shape[0])
        qkv_dim = int(mixed_qkv.shape[1])
        dev = mixed_qkv.device
        num_slots, H, HV, V, _K, stride_state_slot, fused_rmsnorm = validate_decode_inputs(
            B, qkv_dim, dev, a, b, A_log, dt_bias, ssm_states, ssm_state_indices,
            z=z, norm_weight=norm_weight,
            a_col_off=a_col_off, b_col_off=b_col_off, z_col_off=z_col_off, out=out,
        )
        state_bf16 = ssm_states.dtype == torch.bfloat16

        if fused_rmsnorm:
            assert z is not None and norm_weight is not None
            if z.ndim == 3:
                if int(z.stride(1)) != V:
                    z = z.contiguous()
                z_2d = z.view(B, HV * V)
            else:
                z_2d = z
        else:
            z_2d = mixed_qkv
            norm_weight = A_log

        out_t = torch.empty((B, HV, V), dtype=torch.bfloat16, device=dev) if out is None else out
        if B == 0:
            return out_t

        # Enforce 16B alignment on mixed_qkv rows for vectorized 64-bit Q/K loads.
        # Note: clone(memory_format=contiguous) guarantees a fresh 256B-aligned allocation even
        # when mixed_qkv is already contiguous at an unaligned base offset.
        if (mixed_qkv.data_ptr() % 16) != 0 or (int(mixed_qkv.stride(0)) % 8) != 0:
            mixed_qkv = mixed_qkv.clone(memory_format=torch.contiguous_format)
        if not ssm_state_indices.is_contiguous():
            ssm_state_indices = ssm_state_indices.contiguous()
        if not A_log.is_contiguous():
            A_log = A_log.contiguous()
        if not dt_bias.is_contiguous():
            dt_bias = dt_bias.contiguous()
        if not norm_weight.is_contiguous():
            norm_weight = norm_weight.contiguous()

        total_heads = B * HV
        if fused_rmsnorm:
            # 4-CTA DSMEM split-V wins while 1-CTA/head under-fills or wave-quantizes 148 SMs:
            # FP32 <= 256 heads (B<=8 on HV=32: 1.13-1.44x faster), BF16 <= 128 heads (B<=4: 1.09-1.22x faster).
            use_c4 = (not state_bf16 and total_heads <= 256) or (state_bf16 and total_heads <= 128)
            if state_bf16:
                kname = "sm100_gdn_decode_bf16_rmsnorm_c4" if use_c4 else "sm100_gdn_decode_bf16_rmsnorm"
            else:
                kname = "sm100_gdn_decode_fp32_rmsnorm_c4" if use_c4 else "sm100_gdn_decode_fp32_rmsnorm"
            split_v = 4 if use_c4 else 1
        else:
            kname = "sm100_gdn_decode_bf16_plain" if state_bf16 else "sm100_gdn_decode_fp32_plain"
            if total_heads < 128:
                split_v = 4
            elif total_heads < 256:
                split_v = 2
            else:
                split_v = 1

        pdl = _gdn_pdl_flag()
        fn = get_kernel(kname, 10)
        with device_guard(dev):
            fn(
                _flat_u16_storage(mixed_qkv),
                _flat_u16_storage(a),
                _flat_u16_storage(b),
                _flat_u8_storage(A_log),
                _flat_u8_storage(dt_bias),
                _flat_u8_storage(ssm_states),
                _flat_u8_storage(ssm_state_indices),
                _flat_u16_storage(z_2d),
                _flat_u8_storage(norm_weight),
                out_t.view(torch.uint16).reshape(-1),
                B,
                H,
                HV,
                num_slots,
                int(mixed_qkv.stride(0)),
                int(a.stride(0)),
                int(a_col_off),
                int(b.stride(0)),
                int(b_col_off),
                stride_state_slot,
                int(z_2d.stride(0)),
                int(z_col_off) if fused_rmsnorm else 0,
                float(scale),
                float(norm_eps),
                1 if use_qk_l2norm else 0,
                1 if ssm_state_indices.dtype == torch.int64 else 0,
                1 if A_log.dtype == torch.float32 else 0,
                1 if dt_bias.dtype == torch.float32 else 0,
                1 if norm_weight.dtype == torch.float32 else 0,
                split_v,
                int(pad_slot_id),
                pdl,
            )
        return out_t

    def conv1d_update(
        self,
        mixed_qkvz: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state_indices: torch.Tensor,
        *,
        conv_bias: Optional[torch.Tensor] = None,
        qkv_dim: Optional[int] = None,
        silu_activation: bool = True,
        pad_slot_id: int = -1,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mixed_qkvz.ndim != 2 or mixed_qkvz.dtype != torch.bfloat16 or mixed_qkvz.stride(-1) != 1:
            raise ValueError(f"gdn.conv1d_update: mixed_qkvz must be 2D bf16 stride(-1)==1, got {mixed_qkvz.dtype} {tuple(mixed_qkvz.shape)}")
        if conv_state.ndim != 3 or conv_state.dtype != torch.bfloat16:
            raise ValueError(f"gdn.conv1d_update: conv_state must be 3D bf16 [slots, D, 3], got {conv_state.dtype} {tuple(conv_state.shape)}")
        if conv_weight.ndim != 2 or conv_weight.dtype != torch.bfloat16 or int(conv_weight.shape[1]) != 4:
            raise ValueError(f"gdn.conv1d_update: conv_weight must be 2D bf16 [D, 4], got {conv_weight.dtype} {tuple(conv_weight.shape)}")
        if conv_state_indices.ndim != 1 or conv_state_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"gdn.conv1d_update: conv_state_indices must be 1D int32/int64, got {conv_state_indices.dtype}")

        B = int(mixed_qkvz.shape[0])
        num_slots, st_dim, st_len = (int(x) for x in conv_state.shape)
        D = int(conv_weight.shape[0]) if qkv_dim is None else int(qkv_dim)
        if st_dim != D or int(conv_weight.shape[0]) != D or st_len != 3:
            raise ValueError(f"gdn.conv1d_update: requires conv_state [slots, {D}, 3] and conv_weight [{D}, 4]; got {tuple(conv_state.shape)}, {tuple(conv_weight.shape)}")
        if int(mixed_qkvz.shape[1]) < D or int(conv_state_indices.shape[0]) != B:
            raise ValueError("gdn.conv1d_update: dimension or batch mismatch")
        if int(conv_state.stride(2)) != 1 or int(conv_state.stride(1)) != 3:
            raise ValueError(f"gdn.conv1d_update: conv_state inner dims [D, 3] must be contiguous; got strides {conv_state.stride()}")

        stride_state_slot = int(conv_state.stride(0))
        dev = mixed_qkvz.device
        for name, t in (("conv_state", conv_state), ("conv_weight", conv_weight), ("conv_state_indices", conv_state_indices)):
            if t.device != dev:
                raise ValueError(f"gdn.conv1d_update: {name} on {t.device}, expected {dev}")

        has_bias = conv_bias is not None
        if has_bias:
            if conv_bias.device != dev or conv_bias.dtype != torch.bfloat16 or conv_bias.ndim != 1 or int(conv_bias.shape[0]) != D:
                raise ValueError(f"gdn.conv1d_update: conv_bias must be 1D [{D}] bf16 on {dev}")
            bias_t = conv_bias if conv_bias.is_contiguous() else conv_bias.contiguous()
        else:
            bias_t = conv_weight

        if out is None:
            out_t = torch.empty((B, D), dtype=torch.bfloat16, device=dev)
        else:
            if out.device != dev or out.dtype != torch.bfloat16 or not out.is_contiguous() or tuple(out.shape) != (B, D):
                raise ValueError(f"gdn.conv1d_update: out must be contiguous bf16 [{B}, {D}] on {dev}")
            out_t = out

        if B == 0 or D == 0:
            return out_t

        if not conv_weight.is_contiguous():
            conv_weight = conv_weight.contiguous()
        if not conv_state_indices.is_contiguous():
            conv_state_indices = conv_state_indices.contiguous()

        stride_qkvz_row = int(mixed_qkvz.stride(0))
        can_vec128 = int(
            D % 8 == 0
            and stride_qkvz_row % 8 == 0
            and stride_state_slot % 8 == 0
            and mixed_qkvz.data_ptr() % 16 == 0
            and conv_state.data_ptr() % 16 == 0
            and conv_weight.data_ptr() % 16 == 0
            and out_t.data_ptr() % 16 == 0
        )

        pdl = _gdn_pdl_flag()
        fn = get_kernel("sm100_gdn_conv1d_update", 10)
        with device_guard(dev):
            fn(
                _flat_u16_storage(mixed_qkvz),
                _flat_u16_storage(conv_state),
                conv_weight.view(torch.uint16).reshape(-1),
                bias_t.view(torch.uint16).reshape(-1),
                _flat_u8_storage(conv_state_indices),
                out_t.view(torch.uint16).reshape(-1),
                B,
                D,
                num_slots,
                stride_qkvz_row,
                stride_state_slot,
                1 if has_bias else 0,
                1 if silu_activation else 0,
                int(pad_slot_id),
                1 if conv_state_indices.dtype == torch.int64 else 0,
                can_vec128,
                pdl,
            )
        return out_t
