"""Phase 3 Dense GEMM kernel specs (SM120 / RTX 5090 AOT manifest)."""
from __future__ import annotations

from build.manifest import KernelSpec, _env_stream, _fake_1d


def _fake_2d_rowmajor(cute, dtype, dim0, dim1, align_bytes: int):
    return cute.runtime.make_fake_compact_tensor(
        dtype, (dim0, dim1), stride_order=(1, 0), assumed_align=align_bytes
    )


def _mxfp8_bf16_tvm_args(cute, cutlass, native):
    """Pass physical PyTorch matrices while preserving the plain-C export ABI.

    DP has two native TMA matrices, small-M has only flat buffers. Reuse the
    native M/N/K symbols when present and keep all auxiliary arguments intact.
    """
    smallm = len(native[0].shape) == 1
    if smallm:
        m, n, k = cute.sym_int(), cute.sym_int(), cute.sym_int()
    else:
        m, k = native[0].shape
        n = native[1].shape[0]

    def scale():
        # Both packed orientations, including singleton axes, are checked in
        # Python before host code reinterprets the buffer in storage order.
        return cute.runtime.make_fake_tensor(
            cutlass.Int32, (cute.sym_int64(), cute.sym_int64()), (cute.sym_int64(), cute.sym_int64()),
            assumed_align=4 if smallm else 16,
        )

    x = _fake_2d_rowmajor(cute, cutlass.Float8E4M3FN, m, k, 16)
    w = _fake_2d_rowmajor(cute, cutlass.Float8E4M3FN, n, k, 16)
    out = _fake_2d_rowmajor(cute, cutlass.BFloat16, m, n, 2)
    inputs = (x, scale(), w, scale()) if smallm else (x, w, scale(), scale())
    return (*inputs, *native[4:6], out, *native[7:])


def _dense_mxfp4_bf16_sk_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=16)
    k_sym = cute.sym_int(divisibility=128)
    kh_sym = cute.sym_int(divisibility=64)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, kh_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Float32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_mxfp4_bf16_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=16)
    k_sym = cute.sym_int(divisibility=128)
    kh_sym = cute.sym_int(divisibility=64)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, kh_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_mxfp4_quant_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=128)
    k_sym = cute.sym_int(divisibility=128)
    kh_sym = cute.sym_int(divisibility=64)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, kh_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint8, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_mxfp4_splitk_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=16)
    k_sym = cute.sym_int(divisibility=128)
    kh_sym = cute.sym_int(divisibility=64)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, kh_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Float32, 16),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_mxfp8_bf16_sk_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=128)
    k_sym = cute.sym_int(divisibility=128)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, k_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Float32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_mxfp8_bf16_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=128)
    k_sym = cute.sym_int(divisibility=128)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, k_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_mxfp8_quant_sk_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=128)
    k_sym = cute.sym_int(divisibility=128)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, k_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint8, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_mxfp8_quant_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=128)
    k_sym = cute.sym_int(divisibility=128)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, k_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint8, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_mxfp8_splitk_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=128)
    k_sym = cute.sym_int(divisibility=128)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, k_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Float32, 16),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_mxfp8_splitk_bf16p_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=128)
    k_sym = cute.sym_int(divisibility=128)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, k_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 16),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_splitk_reduce_bf16_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_splitk_reduce_bf16p_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint16, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 16),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_splitk_reduce_quant_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Float32, 4),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint8, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_splitk_reduce_quant_bf16p_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint16, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint8, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_splitk_reduce_rmsnorm_args(cute, cutlass):
    # S1-D: partials f32, residual u16 (in place), norm_w u16, bf16 out u16 (or a dummy), xq u8, sx i32;
    # M, N, m_pad, split_k, is_offset, write_bf16, grid_x; eps (float); pdl.
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Float32, 16),
        _fake_1d(cute, cutlass.Uint16, 16),
        _fake_1d(cute, cutlass.Uint16, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint8, 8),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32,
        cutlass.Float32(0.0),
        i32,
        _env_stream(cute),
    )


def _dense_smallm_bf16x_m8_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int64, 8),
        _fake_1d(cute, cutlass.Uint8, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_smallm_prequant_m8_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint8, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint8, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_smallm_bf16x_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Int64, 8),
        _fake_1d(cute, cutlass.Uint8, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_smallm_prequant_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint8, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint8, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_bsfp8_128x128_sk_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=128)
    k_sym = cute.sym_int(divisibility=128)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, k_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Float32, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_bsfp8_tma_dp_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=128)
    k_sym = cute.sym_int(divisibility=128)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, k_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_bsfp8_tma_dp_n64_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=64)
    k_sym = cute.sym_int(divisibility=128)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, k_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 2),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_bsfp8_tma_splitk_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=64)
    k_sym = cute.sym_int(divisibility=128)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, k_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 16),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_bsfp8_tma_splitk_128_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    m_sym = cute.sym_int()
    n_sym = cute.sym_int(divisibility=128)
    k_sym = cute.sym_int(divisibility=128)
    return (
        _fake_2d_rowmajor(cute, cutlass.Uint8, m_sym, k_sym, 16),
        _fake_2d_rowmajor(cute, cutlass.Uint8, n_sym, k_sym, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Int32, 16),
        _fake_1d(cute, cutlass.Uint16, 16),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_bsfp8_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint8, 16),
        _fake_1d(cute, cutlass.Uint8, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Uint16, 2),
        i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_bsfp8_splitk_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint8, 16),
        _fake_1d(cute, cutlass.Uint8, 16),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Int32, 4),
        _fake_1d(cute, cutlass.Float32, 4),
        i32, i32, i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


def _dense_bf16_args(cute, cutlass):
    i32 = cutlass.Int32(0)
    return (
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        _fake_1d(cute, cutlass.Uint16, 2),
        i32, i32, i32, i32, i32, i32, i32,
        _env_stream(cute),
    )


DENSE_SPECS: tuple[KernelSpec, ...] = (
    # General SM120 MXFP8 block-scaled dense GEMM (Persistent Hybrid Stream-K + split-K + quantized output)
    KernelSpec(
        name="dense_mxfp8_bf16_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "batch_invariant", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_bf16_sk_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
        workspace_formula="sm_count * 65536",
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_256x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_256x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "batch_invariant", "pdl_enabled"),
        reg_cap=255,
        make_fake_args=_dense_mxfp8_bf16_sk_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
        workspace_formula="sm_count * 131072",
    ),
    KernelSpec(
        name="dense_mxfp8_quant_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_quant_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "batch_invariant", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_quant_sk_args,
        workspace_formula="sm_count * 65536",
    ),
    KernelSpec(
        name="dense_mxfp8_quant_128x64_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_quant_128x64_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_quant_args,
    ),
    KernelSpec(
        name="dense_mxfp8_quant_64x64_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_quant_64x64_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_mxfp8_quant_args,
    ),
    KernelSpec(
        name="dense_mxfp8_quant_32x64_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_quant_32x64_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_mxfp8_quant_args,
    ),
    KernelSpec(
        name="dense_mxfp8_quant_32x64_bk128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_quant_32x64_bk128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_mxfp8_quant_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_128x64_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_128x64_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_bf16_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_160x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_160x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=224,
        make_fake_args=_dense_mxfp8_bf16_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_mxfp8_quant_160x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_quant_160x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=224,
        make_fake_args=_dense_mxfp8_quant_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_96x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_96x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_bf16_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_mxfp8_quant_96x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_quant_96x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_quant_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_64x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_64x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_bf16_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_mxfp8_quant_64x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_quant_64x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_quant_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_32x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_32x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_bf16_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_mxfp8_quant_32x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_quant_32x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_quant_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_16x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_16x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_bf16_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_mxfp8_quant_16x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_quant_16x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_quant_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_64x64_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_64x64_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_mxfp8_bf16_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_32x64_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_32x64_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_mxfp8_bf16_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_32x64_bk128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_32x64_bk128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_mxfp8_bf16_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_16x64_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_bf16_16x64_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_bf16_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_mxfp8_quant_16x64_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_quant_16x64_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_quant_args,
    ),
    KernelSpec(
        name="dense_mxfp8_splitk_96x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_splitk_96x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_splitk_args,
        workspace_formula="split_k * M * N * 4",
    ),
    KernelSpec(
        name="dense_mxfp8_splitk_128x128_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_splitk_128x128_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_splitk_args,
        workspace_formula="split_k * M * N * 4",
    ),
    KernelSpec(
        name="dense_mxfp8_splitk_128x64_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_splitk_128x64_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_splitk_args,
        workspace_formula="split_k * M * N * 4",
    ),
    KernelSpec(
        name="dense_mxfp8_splitk_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_splitk_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_splitk_args,
        workspace_formula="split_k * M * N * 4",
    ),
    KernelSpec(
        name="dense_mxfp8_splitk_32x64_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_mxfp8_splitk_32x64_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=168,
        make_fake_args=_dense_mxfp8_splitk_args,
        workspace_formula="split_k * M * N * 4",
    ),
    KernelSpec(
        name="dense_splitk_reduce_bf16_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_splitk_reduce_bf16_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("pdl_enabled",),
        reg_cap=96,
        make_fake_args=_dense_splitk_reduce_bf16_args,
    ),
    KernelSpec(
        name="dense_splitk_reduce_bf16p_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_splitk_reduce_bf16p_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("pdl_enabled",),
        reg_cap=96,
        make_fake_args=_dense_splitk_reduce_bf16p_args,
    ),
    KernelSpec(
        name="dense_splitk_reduce_quant_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_splitk_reduce_quant_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("pdl_enabled",),
        reg_cap=96,
        make_fake_args=_dense_splitk_reduce_quant_args,
    ),
    # S1-D: split-K reduce + residual add + RMSNorm [+ BF16] + 1x32 MXFP8 quant, one CTA per row (keel norm epilogue).
    KernelSpec(
        name="dense_splitk_reduce_rmsnorm_sm120",
        module="kernels.sm120.dense_mxfp8",
        fn="dense_splitk_reduce_rmsnorm_sm120",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("pdl_enabled",),
        reg_cap=128,
        make_fake_args=_dense_splitk_reduce_rmsnorm_args,
    ),
    # Decode-band small-M (M <= 64) SM120 MXFP8 kernels (G2 fused bf16x + G1 pre-quantized)
    KernelSpec(
        name="dense_smallm_bf16x_m8_rt1_sm120",
        module="kernels.sm120.dense_smallm",
        fn="dense_smallm_bf16x_m8_rt1_sm120",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=224,
        make_fake_args=_dense_smallm_bf16x_m8_args,
    ),
    KernelSpec(
        name="dense_smallm_prequant_m8_rt1_sm120",
        module="kernels.sm120.dense_smallm",
        fn="dense_smallm_prequant_m8_rt1_sm120",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=224,
        make_fake_args=_dense_smallm_prequant_m8_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_smallm_bf16x_m8_sm120",
        module="kernels.sm120.dense_smallm",
        fn="dense_smallm_bf16x_m8_sm120",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=224,
        make_fake_args=_dense_smallm_bf16x_m8_args,
    ),
    KernelSpec(
        name="dense_smallm_prequant_m8_sm120",
        module="kernels.sm120.dense_smallm",
        fn="dense_smallm_prequant_m8_sm120",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=224,
        make_fake_args=_dense_smallm_prequant_m8_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_smallm_bf16x_m16_rt1_sm120",
        module="kernels.sm120.dense_smallm",
        fn="dense_smallm_bf16x_m16_rt1_sm120",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=128,
        make_fake_args=_dense_smallm_bf16x_args,
    ),
    KernelSpec(
        name="dense_smallm_prequant_m16_rt1_sm120",
        module="kernels.sm120.dense_smallm",
        fn="dense_smallm_prequant_m16_rt1_sm120",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=128,
        make_fake_args=_dense_smallm_prequant_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_smallm_bf16x_m16_rt2_sm120",
        module="kernels.sm120.dense_smallm",
        fn="dense_smallm_bf16x_m16_rt2_sm120",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=224,
        make_fake_args=_dense_smallm_bf16x_args,
    ),
    KernelSpec(
        name="dense_smallm_prequant_m16_rt2_sm120",
        module="kernels.sm120.dense_smallm",
        fn="dense_smallm_prequant_m16_rt2_sm120",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=224,
        make_fake_args=_dense_smallm_prequant_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    KernelSpec(
        name="dense_smallm_bf16x_sm120",
        module="kernels.sm120.dense_smallm",
        fn="dense_smallm_bf16x_sm120",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=224,
        make_fake_args=_dense_smallm_bf16x_args,
    ),
    KernelSpec(
        name="dense_smallm_prequant_sm120",
        module="kernels.sm120.dense_smallm",
        fn="dense_smallm_prequant_sm120",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=224,
        make_fake_args=_dense_smallm_prequant_args,
        tvm_ffi_adapter=_mxfp8_bf16_tvm_args,
    ),
    # Block-FP8 (1x128 x 128x128) + BF16 dense GEMM kernels
    KernelSpec(
        name="dense_bsfp8_256x128_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_256x128_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "batch_invariant", "pdl_enabled"),
        reg_cap=255,
        make_fake_args=_dense_bsfp8_128x128_sk_args,
        workspace_formula="sm_count * 131072",
    ),
    KernelSpec(
        name="dense_bsfp8_128x128_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_128x128_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "batch_invariant", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_bsfp8_128x128_sk_args,
        workspace_formula="sm_count * 65536",
    ),
    KernelSpec(
        name="dense_bsfp8_160x128_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_160x128_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=224,
        make_fake_args=_dense_bsfp8_tma_dp_args,
    ),
    KernelSpec(
        name="dense_bsfp8_96x128_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_96x128_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_bsfp8_tma_dp_args,
    ),
    KernelSpec(
        name="dense_bsfp8_64x128_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_64x128_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_bsfp8_tma_dp_args,
    ),
    KernelSpec(
        name="dense_bsfp8_32x128_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_32x128_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_bsfp8_tma_dp_args,
    ),
    KernelSpec(
        name="dense_bsfp8_16x128_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_16x128_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_bsfp8_tma_dp_args,
    ),
    KernelSpec(
        name="dense_bsfp8_128x64_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_128x64_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_bsfp8_tma_dp_n64_args,
    ),
    KernelSpec(
        name="dense_bsfp8_64x64_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_64x64_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_bsfp8_tma_dp_n64_args,
    ),
    KernelSpec(
        name="dense_bsfp8_32x64_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_32x64_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_bsfp8_tma_dp_n64_args,
    ),
    KernelSpec(
        name="dense_bsfp8_16x64_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_16x64_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_bsfp8_tma_dp_n64_args,
    ),
    KernelSpec(
        name="dense_bsfp8_splitk_96x128_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_splitk_96x128_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=168,
        make_fake_args=_dense_bsfp8_tma_splitk_128_args,
        workspace_formula="split_k * M * N * 2",
    ),
    KernelSpec(
        name="dense_bsfp8_splitk_128x128_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_splitk_128x128_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=168,
        make_fake_args=_dense_bsfp8_tma_splitk_128_args,
        workspace_formula="split_k * M * N * 2",
    ),
    KernelSpec(
        name="dense_bsfp8_splitk_128x64_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_splitk_128x64_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=168,
        make_fake_args=_dense_bsfp8_tma_splitk_args,
        workspace_formula="split_k * M * N * 2",
    ),
    KernelSpec(
        name="dense_bsfp8_splitk_64x64_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_splitk_64x64_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=128,
        make_fake_args=_dense_bsfp8_tma_splitk_args,
        workspace_formula="split_k * M * N * 2",
    ),
    KernelSpec(
        name="dense_bsfp8_splitk_32x64_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_splitk_32x64_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=128,
        make_fake_args=_dense_bsfp8_tma_splitk_args,
        workspace_formula="split_k * M * N * 2",
    ),
    KernelSpec(
        name="dense_bsfp8_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_bsfp8_args,
    ),
    KernelSpec(
        name="dense_bsfp8_splitk_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bsfp8_splitk_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=168,
        make_fake_args=_dense_bsfp8_splitk_args,
        workspace_formula="split_k * M * N * 4",
    ),
    KernelSpec(
        name="dense_bf16_sm120",
        module="kernels.sm120.dense_bsfp8",
        fn="dense_bf16_sm120",
        family="dense",
        tuning_family="dense_bsfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_bf16_args,
    ),
    # Native MXFP8 activations x MXFP4 checkpoint weights.
    KernelSpec(
        name="dense_mxfp8_bf16_sm120_fp4",
        module="kernels.sm120.dense_mxfp4",
        fn="dense_mxfp8_bf16_sm120_fp4",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "batch_invariant", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp4_bf16_sk_args,
        workspace_formula="sm_count * 65536",
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_256x128_sm120_fp4",
        module="kernels.sm120.dense_mxfp4",
        fn="dense_mxfp8_bf16_256x128_sm120_fp4",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "batch_invariant", "pdl_enabled"),
        reg_cap=255,
        make_fake_args=_dense_mxfp4_bf16_sk_args,
        workspace_formula="sm_count * 131072",
    ),
    KernelSpec(
        name="dense_mxfp8_quant_sm120_fp4",
        module="kernels.sm120.dense_mxfp4",
        fn="dense_mxfp8_quant_sm120_fp4",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=168,
        make_fake_args=_dense_mxfp4_quant_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_128x64_sm120_fp4",
        module="kernels.sm120.dense_mxfp4",
        fn="dense_mxfp8_bf16_128x64_sm120_fp4",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_mxfp4_bf16_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_64x64_sm120_fp4",
        module="kernels.sm120.dense_mxfp4",
        fn="dense_mxfp8_bf16_64x64_sm120_fp4",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_mxfp4_bf16_args,
    ),
    KernelSpec(
        name="dense_mxfp8_bf16_32x64_sm120_fp4",
        module="kernels.sm120.dense_mxfp4",
        fn="dense_mxfp8_bf16_32x64_sm120_fp4",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("raster_swizzle_log2", "pdl_enabled"),
        reg_cap=128,
        make_fake_args=_dense_mxfp4_bf16_args,
    ),
    KernelSpec(
        name="dense_mxfp8_splitk_sm120_fp4",
        module="kernels.sm120.dense_mxfp4",
        fn="dense_mxfp8_splitk_sm120_fp4",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=(
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        reg_cap=168,
        make_fake_args=_dense_mxfp4_splitk_args,
        workspace_formula="split_k * M * N * 4",
    ),
    KernelSpec(
        name="dense_smallm_bf16x_m8_rt1_sm120_fp4",
        module="kernels.sm120.dense_smallm_fp4",
        fn="dense_smallm_bf16x_m8_rt1_sm120_fp4",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=128,
        make_fake_args=_dense_smallm_bf16x_m8_args,
    ),
    KernelSpec(
        name="dense_smallm_prequant_m8_rt1_sm120_fp4",
        module="kernels.sm120.dense_smallm_fp4",
        fn="dense_smallm_prequant_m8_rt1_sm120_fp4",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=128,
        make_fake_args=_dense_smallm_prequant_m8_args,
    ),
    KernelSpec(
        name="dense_smallm_bf16x_m8_sm120_fp4",
        module="kernels.sm120.dense_smallm_fp4",
        fn="dense_smallm_bf16x_m8_sm120_fp4",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=128,
        make_fake_args=_dense_smallm_bf16x_m8_args,
    ),
    KernelSpec(
        name="dense_smallm_prequant_m8_sm120_fp4",
        module="kernels.sm120.dense_smallm_fp4",
        fn="dense_smallm_prequant_m8_sm120_fp4",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=128,
        make_fake_args=_dense_smallm_prequant_m8_args,
    ),
    KernelSpec(
        name="dense_smallm_bf16x_m16_rt1_sm120_fp4",
        module="kernels.sm120.dense_smallm_fp4",
        fn="dense_smallm_bf16x_m16_rt1_sm120_fp4",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=128,
        make_fake_args=_dense_smallm_bf16x_args,
    ),
    KernelSpec(
        name="dense_smallm_prequant_m16_rt1_sm120_fp4",
        module="kernels.sm120.dense_smallm_fp4",
        fn="dense_smallm_prequant_m16_rt1_sm120_fp4",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=128,
        make_fake_args=_dense_smallm_prequant_args,
    ),
    KernelSpec(
        name="dense_smallm_bf16x_sm120_fp4",
        module="kernels.sm120.dense_smallm_fp4",
        fn="dense_smallm_bf16x_sm120_fp4",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=224,
        make_fake_args=_dense_smallm_bf16x_args,
    ),
    KernelSpec(
        name="dense_smallm_prequant_sm120_fp4",
        module="kernels.sm120.dense_smallm_fp4",
        fn="dense_smallm_prequant_sm120_fp4",
        family="dense",
        tuning_family="dense_smallm",
        route_fields=("pdl_enabled",),
        reg_cap=224,
        make_fake_args=_dense_smallm_prequant_args,
    ),
)
