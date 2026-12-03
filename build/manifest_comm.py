"""PCIe Gen 5 P2P communication kernel specs (SM120 / RTX 5090 / sm_120a)."""
from __future__ import annotations

from build.manifest import KernelSpec, _env_stream, _fake_1d


def _p2p_selftest_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _fake_1d(cute, cutlass.Int32, 4),
        i64, i64,
        i32,
        i64,
        _env_stream(cute),
    )


def _p2p_allreduce_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int64, 16),
        i64, i64, i64, i64, i64,
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        i64,
        _env_stream(cute),
    )


def _p2p_allreduce_rmsnorm_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    f32 = cutlass.Float32(0.0)
    return (
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int64, 16),
        i64, i64, i64, i64, i64,
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        f32, f32,
        i32, i32, i32,
        i64,
        _env_stream(cute),
    )


def _moe_combine_p2p_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    return (
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Float32, 4),
        i64, i64, i64, i64, i64,
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        i64,
        _env_stream(cute),
    )


def _moe_combine_p2p_rmsnorm_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    i64 = cutlass.Int64(0)
    f32 = cutlass.Float32(0.0)
    return (
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int64, 16),
        _fake_1d(cute, cutlass.Int64, 16),
        i64, i64, i64, i64, i64,
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        f32, f32,
        i32, i32, i32,
        i64,
        _env_stream(cute),
    )


COMM_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="p2p_selftest_sm120",
        module="kernels.sm120.comm_p2p",
        fn="p2p_selftest_sm120",
        family="comm",
        tuning_family=None,
        route_fields=(),
        reg_cap=64,
        make_fake_args=_p2p_selftest_args,
    ),
    KernelSpec(
        name="p2p_allreduce_sm120",
        module="kernels.sm120.comm_p2p",
        fn="p2p_allreduce_sm120",
        family="comm",
        tuning_family=None,
        route_fields=(),
        reg_cap=64,
        make_fake_args=_p2p_allreduce_args,
    ),
    KernelSpec(
        name="p2p_allreduce_rmsnorm_sm120",
        module="kernels.sm120.comm_p2p",
        fn="p2p_allreduce_rmsnorm_sm120",
        family="comm",
        tuning_family=None,
        route_fields=(),
        reg_cap=64,
        make_fake_args=_p2p_allreduce_rmsnorm_args,
    ),
    KernelSpec(
        name="moe_combine_p2p_sm120",
        module="kernels.sm120.comm_p2p",
        fn="moe_combine_p2p_sm120",
        family="comm",
        tuning_family=None,
        route_fields=(),
        reg_cap=64,
        make_fake_args=_moe_combine_p2p_args,
    ),
    KernelSpec(
        name="moe_combine_p2p_rmsnorm_sm120",
        module="kernels.sm120.comm_p2p",
        fn="moe_combine_p2p_rmsnorm_sm120",
        family="comm",
        tuning_family=None,
        route_fields=(),
        reg_cap=64,
        make_fake_args=_moe_combine_p2p_rmsnorm_args,
    ),
)
