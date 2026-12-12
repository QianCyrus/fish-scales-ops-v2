"""AOT kernel manifest for fish-scales-ops V2 (RTX 5090 / sm_120a).

Each entry declares:
- name: exported TVM-FFI C symbol name in libfso_kernels_sm120a.so
- module: Python module path under kernels/
- fn: @cute.jit entrypoint name in that module
- family: op family ('quant', 'dense', 'moe', 'attention')
- tuning_family: section name in tuned/sm120a.json (or None)
- route_fields: required keys from tuned/sm120a.json[tuning_family]
- reg_cap: maximum register budget enforced by build/gates.py (cuobjdump -res-usage)
- make_fake_args: native argument factory, also used by the plain-C exporter
- tvm_ffi_adapter: optional physical input mapping for the Python binding only
"""
from __future__ import annotations

import dataclasses
from typing import Any, Callable


@dataclasses.dataclass(frozen=True)
class KernelSpec:
    name: str
    module: str
    fn: str
    family: str
    tuning_family: str | None
    route_fields: tuple[str, ...]
    reg_cap: int
    make_fake_args: Callable[[Any, Any], tuple[Any, ...]]
    workspace_formula: str = "0"
    tvm_ffi_adapter: Callable[[Any, Any, tuple[Any, ...]], tuple[Any, ...]] | None = None


def _fake_1d(cute, dtype, align_bytes: int):
    sym = cute.sym_int64()
    return cute.runtime.make_fake_compact_tensor(dtype, (sym,), assumed_align=align_bytes)


def _env_stream(cute):
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


def _quant_1x32_fp32_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint8, 1),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _quant_1x32_packed_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int64, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _silu_1x32_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int64, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _quant_1x128_fp32_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int64, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _quant_1x128_packed_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int64, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _quant_128x128_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint8, 1),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32,
        _env_stream(cute),
    )


def _repack_per_row_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32,
        _env_stream(cute),
    )


def _repack_expand_n_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _quant_1x32_grouped_gather_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int64, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _silu_1x32_grouped_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int64, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


QUANT_SPECS: tuple[KernelSpec, ...] = (
    # Phase 2: Complete quant & scale-repack family on sm_120a
    KernelSpec(
        name="quantize_1x32_fp32_sm120",
        module="kernels.sm120.quant",
        fn="quantize_1x32_fp32_sm120",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_quant_1x32_fp32_args,
    ),
    KernelSpec(
        name="quantize_1x32_packed_sm120",
        module="kernels.sm120.quant",
        fn="quantize_1x32_packed_sm120",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_quant_1x32_packed_args,
    ),
    KernelSpec(
        name="silu_chunk_mul_quantize_1x32_sm120",
        module="kernels.sm120.quant",
        fn="silu_chunk_mul_quantize_1x32_sm120",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_silu_1x32_args,
    ),
    KernelSpec(
        name="quantize_1x128_fp32_sm120",
        module="kernels.sm120.quant",
        fn="quantize_1x128_fp32_sm120",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_quant_1x128_fp32_args,
    ),
    KernelSpec(
        name="quantize_1x128_packed_sm120",
        module="kernels.sm120.quant",
        fn="quantize_1x128_packed_sm120",
        family="quant",
        tuning_family="quant",
        route_fields=("pdl_enabled",),
        reg_cap=64,
        make_fake_args=_quant_1x128_packed_args,
    ),
    KernelSpec(
        name="quantize_128x128_sm120",
        module="kernels.sm120.quant",
        fn="quantize_128x128_sm120",
        family="quant",
        tuning_family="quant",
        route_fields=(),
        reg_cap=64,
        make_fake_args=_quant_128x128_args,
    ),
    KernelSpec(
        name="repack_ue8m0_per_row_sm120",
        module="kernels.sm120.quant",
        fn="repack_ue8m0_per_row_sm120",
        family="quant",
        tuning_family="quant",
        route_fields=(),
        reg_cap=48,
        make_fake_args=_repack_per_row_args,
    ),
    KernelSpec(
        name="repack_ue8m0_expand_n_sm120",
        module="kernels.sm120.quant",
        fn="repack_ue8m0_expand_n_sm120",
        family="quant",
        tuning_family="quant",
        route_fields=(),
        reg_cap=48,
        make_fake_args=_repack_expand_n_args,
    ),
    KernelSpec(
        name="quantize_1x32_grouped_gather_sm120",
        module="kernels.sm120.quant",
        fn="quantize_1x32_grouped_gather_sm120",
        family="quant",
        tuning_family="quant",
        route_fields=("scatter_min_waves", "flat_max_waves", "stride_waves", "pdl_enabled", "force_route"),
        reg_cap=64,
        make_fake_args=_quant_1x32_grouped_gather_args,
    ),
    KernelSpec(
        name="silu_chunk_mul_quantize_1x32_grouped_sm120",
        module="kernels.sm120.quant",
        fn="silu_chunk_mul_quantize_1x32_grouped_sm120",
        family="quant",
        tuning_family="quant",
        route_fields=("flat_max_waves", "stride_waves", "pdl_enabled"),
        reg_cap=64,
        make_fake_args=_silu_1x32_grouped_args,
    ),
)

from build.manifest_dense import DENSE_SPECS  # noqa: E402
from build.manifest_moe import MOE_SPECS  # noqa: E402
from build.manifest_attn import ATTN_SPECS  # noqa: E402
from build.manifest_comm import COMM_SPECS  # noqa: E402

SM120_KERNELS: tuple[KernelSpec, ...] = (
    QUANT_SPECS + tuple(DENSE_SPECS) + tuple(MOE_SPECS) + tuple(ATTN_SPECS) + tuple(COMM_SPECS)
)
