"""Dense epilogue arguments, validation, and per-route support table (interface v1)."""
from __future__ import annotations

import dataclasses
from typing import Optional

import torch

ACTIVATIONS = ("gelu_erf",)
ACT_CODES = {None: 0, "gelu_erf": 1}
UNSERVED_ACTIVATIONS = ("gelu", "gelu_tanh", "quick_gelu", "silu", "swish", "relu", "relu2", "swiglu", "geglu")

SERVED: dict[str, frozenset] = {
    "sm90": frozenset({"bias", "residual", "activation"}),
    "sm100.decode": frozenset({"bias", "residual", "activation"}),
    "sm100.smm": frozenset({"bias"}),
    "sm100.dsl": frozenset(),
    "sm100.cascade": frozenset({"bias", "residual", "activation", "quantized"}),
    "sm100.mxfp8": frozenset({"bias", "residual", "activation", "quantized"}),
    "sm120.mxfp8": frozenset({"bias", "residual", "activation", "quantized"}),
    "sm120.smallm": frozenset({"bias", "residual", "activation"}),
    "sm120.fp8": frozenset(),
}

ROUTE_LABELS = {
    "sm90": "sm_90, the DeepGEMM JIT route gemm_dispatch_sm90",
    "sm100.decode": "sm_100/sm_103, the M <= 64 CuTe-DSL decode row",
    "sm100.smm": "sm_100/sm_103, tier 1, cuBLAS scaled_mm",
    "sm100.dsl": "sm_100/sm_103, tier 2, the CuTe-DSL persistent kernel",
    "sm100.cascade": "sm_100/sm_103, tier 3, the C++ CUTLASS cascade gemm_dispatch_sm100_mxfp8",
    "sm100.mxfp8": "sm_100/sm_103, the CuTe-DSL AOT MXFP8 dense kernel",
    "sm120.mxfp8": "sm_120/sm_121, the CuTe-DSL AOT MXFP8 dense kernel",
    "sm120.smallm": "sm_120/sm_121, the small-M route of the decode band (M <= 64), sm120.smallm",
    "sm120.fp8": "sm_120/sm_121, the block-FP8 1x128 dense kernel",
}


@dataclasses.dataclass(frozen=True, eq=False)
class Epilogue:
    bias: Optional[torch.Tensor] = None
    residual: Optional[torch.Tensor] = None
    activation: Optional[str] = None
    quantized: bool = False

    def fields(self) -> tuple[str, ...]:
        out = []
        if self.bias is not None:
            out.append("bias")
        if self.residual is not None:
            out.append("residual")
        if self.activation is not None:
            out.append("activation")
        if self.quantized:
            out.append("quantized")
        return tuple(out)

    @property
    def act_code(self) -> int:
        return ACT_CODES[self.activation]


def describe_fields(fields) -> str:
    names = {
        "bias": "bias",
        "residual": "residual",
        "activation": "activation 'gelu_erf'",
        "quantized": "quantized output (linear_quantized)",
    }
    return ", ".join(names[f] for f in fields)


def check_activation(activation, ctx: str) -> Optional[str]:
    if activation is None:
        return None
    if isinstance(activation, str) and activation in ACTIVATIONS:
        return activation
    if isinstance(activation, str) and activation.strip().lower() in UNSERVED_ACTIVATIONS:
        raise NotImplementedError(
            f"{ctx}: activation {activation!r} is not served by fish_scales_ops; the served activations are "
            f"{ACTIVATIONS} ('gelu_erf' is 0.5 * v * (1 + erf(v / sqrt(2))) in fp32, torch's F.gelu with "
            f"approximate='none'). Apply other activations to the bf16 result"
        )
    raise ValueError(f"{ctx}: activation must be None or one of {ACTIVATIONS}, got {activation!r}")


def make(
    ctx: str,
    *,
    m: int,
    n: int,
    device,
    bias=None,
    residual=None,
    activation=None,
    quantized: bool = False,
) -> Optional[Epilogue]:
    act = check_activation(activation, ctx)
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise ValueError(f"{ctx}: bias must be a bf16 tensor [N] = [{n}] or None, got {type(bias).__name__}")
        if bias.dtype != torch.bfloat16:
            raise ValueError(f"{ctx}: bias must be bf16 [N] = [{n}], got {bias.dtype}")
        if bias.dim() != 1 or int(bias.shape[0]) != n:
            raise ValueError(f"{ctx}: bias must be 1-D [N] = [{n}], got shape {list(bias.shape)}")
        if bias.device != device:
            raise ValueError(
                f"{ctx}: bias is on {bias.device} and the weight on {device}; both must be on the serving device"
            )
        if not bias.is_contiguous():
            raise ValueError(f"{ctx}: bias must be contiguous, got strides {tuple(bias.stride())}")
    if residual is not None:
        if not isinstance(residual, torch.Tensor):
            raise ValueError(
                f"{ctx}: residual must be a bf16 tensor of the output's shape or None, got {type(residual).__name__}"
            )
        if residual.dtype != torch.bfloat16:
            raise ValueError(f"{ctx}: residual must be bf16, got {residual.dtype}")
        if residual.dim() != 2 or tuple(residual.shape) != (m, n):
            raise ValueError(
                f"{ctx}: residual must have the output's shape [M, N] = [{m}, {n}], got {list(residual.shape)}"
            )
        if residual.device != device:
            raise ValueError(
                f"{ctx}: residual is on {residual.device} and the weight on {device}; both must be on the serving device"
            )
        if not residual.is_contiguous():
            raise ValueError(f"{ctx}: residual must be contiguous, got strides {tuple(residual.stride())}")
    if bias is None and residual is None and act is None and not quantized:
        return None
    return Epilogue(bias=bias, residual=residual, activation=act, quantized=quantized)


def not_served(route: str, epilogue: Epilogue, ctx: str = "") -> Optional[NotImplementedError]:
    missing = [f for f in epilogue.fields() if f not in SERVED[route]]
    head = f"{ctx}: " if ctx else ""
    if not missing:
        return None
    return NotImplementedError(
        f"{head}the dense epilogue ({describe_fields(missing)}) is not implemented yet on the route this call takes "
        f"[{ROUTE_LABELS[route]}] (fish_scales_ops interface v1); call without it and apply it to the bf16 result"
    )


def require(route: str, epilogue: Optional[Epilogue], ctx: str = "") -> None:
    if epilogue is None:
        return
    err = not_served(route, epilogue, ctx)
    if err is not None:
        raise err


def raw_args(epilogue: Optional[Epilogue]) -> tuple:
    if epilogue is None:
        return (None, None, 0)
    return (epilogue.bias, epilogue.residual, epilogue.act_code)
