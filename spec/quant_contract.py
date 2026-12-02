"""Single source of truth for Activation Contract v1 and quantization constants.

Used by:
- Python runtime (fish_scales_ops.dense.activation_contract / _check_x_scale)
- CuTe-DSL quant kernels (kernels/common/quant_math.py, kernels/sm120/quant.py)
- Build pipeline to emit/verify python/fish_scales_ops/include/fso/activation_contract.h
"""
from __future__ import annotations

import pathlib

CONTRACT_VERSION: int = 1
FP8_E4M3_MAX: float = 448.0
MX_AMAX_FLOOR: float = 1e-10
BSFP8_AMAX_FLOOR_BITS: int = 0x2EDC0000  # bf16 nearest to 1e-10f (~1.00044e-10)
MX_VEC_SIZE: int = 32
BSFP8_VEC_SIZE: int = 128
K_MULTIPLE: int = 128


def align_up(v, a: int):
    return (v + a - 1) // a * a


def contract_layout(major: int) -> dict:
    """The x_scale part of activation contract v1 on this architecture family, as data."""
    if major == 9:
        return {
            "format": "bsfp8_1x128",
            "x_scale_dtype": "float32",
            "x_scale_shape": "[align(M, 4), K/128]",
            "x_scale_strides": "(1, align(M, 4)): M fastest, so torch indexing is exact (x_scale[m, kb] is the scale "
                               "of row m, group kb)",
            "x_scale_index": "scale(m, kb) = x_scale[m, kb] = x_scale.data_ptr()[kb * align(M, 4) + m]",
            "padded_rows": "zero (0.f)",
            "rule": "per 128-element group of a row: amax = max |x| in fp32, floored at bf16(1e-10f) = 1.00044e-10 "
                    "(fp32 bits 0x2EDC0000) for every K; qs = 448.f / amax; scale = 1.f / qs (fp32, not a power of "
                    "two); code = cvt.rn.satfinite.e4m3(x * qs). This is the quantize linear(x, w) runs inside "
                    "linear_qx; fso.compat.quantize_1x128_fp8 differs from it for K % 512 == 0 (it floors at 1e-10f) "
                    "on a group whose amax is below 1.00044e-10, and leaves the padded rows unwritten when "
                    "K % 512 != 0",
            "header_functions": ["fso_bsfp8_amax_floor()", "fso_bsfp8_quant_scale(amax, &scale)",
                                 "fso_bsfp8_quantize4(x0, x1, x2, x3, qs)", "fso_bsfp8_scale_index(m, kb, m_pad)"],
        }
    common_rule = ("per 32-element block of a row: amax = max |x| in fp32, floored at 1e-10f; q = 448.f / amax; "
                   "d = 1.f / q; b = exp_field(d) + (mantissa(d) != 0), capped at 254; code = "
                   "cvt.rn.satfinite.e4m3(x * 2^(127 - b)); word(m, kp) = b0 | b1 << 8 | b2 << 16 | b3 << 24 with b_i "
                   "the byte of block 4 * kp + i; byte b means the scale 2^(b - 127)")
    if major == 12:
        return {
            "format": "mxfp8_1x32",
            "x_scale_dtype": "int32",
            "x_scale_shape": "[align(M, 4), K/128]",
            "x_scale_strides": "(1, align(M, 4)): M fastest, so torch indexing is exact (x_scale[m, kp] is word "
                               "(m, kp))",
            "x_scale_index": "word(m, kp) = x_scale[m, kp] = x_scale.data_ptr()[kp * align(M, 4) + m]",
            "padded_rows": "zero words",
            "rule": common_rule,
            "header_functions": ["fso_mx_amax_floor()", "fso_e8m0_from_amax(amax, &quant_scale)",
                                 "fso_mx_quantize4(x0, x1, x2, x3, quant_scale)", "fso_mx_pack_word(b0, b1, b2, b3)",
                                 "fso_mx_sf_word_index_sm120(m, kp, m_pad)"],
        }
    return {
        "format": "mxfp8_1x32",
        "x_scale_dtype": "int32",
        "x_scale_shape": "[align(M, 128) * K/128] (1-D)",
        "x_scale_strides": "(1,)",
        "x_scale_index": "word(m, kp) = x_scale.data_ptr()[((m / 128) * (K/128) + kp) * 128 + (m % 32) * 4 + "
                         "(m % 128) / 32] (the CUTLASS Sm1xxBlockScaledConfig atom layout)",
        "padded_rows": "zero words",
        "rule": common_rule,
        "header_functions": ["fso_mx_amax_floor()", "fso_e8m0_from_amax(amax, &quant_scale)",
                             "fso_mx_quantize4(x0, x1, x2, x3, quant_scale)", "fso_mx_pack_word(b0, b1, b2, b3)",
                             "fso_mx_sf_word_index_sm100(m, kp, k)"],
    }


ACTIVATION_CONTRACT_H = """/*
 * fish_scales_ops activation contract, version 1.
 *
 * Generated from spec/quant_contract.py (single source of truth).
 * Bit-identical C++/CUDA reference for the pre-quantized activation that
 * fso.dense.linear(xq, weight, x_scale=sx) accepts and
 * fso.dense.quantize_activation(x) produces.
 */
#pragma once

#include <cstdint>
#include <cstring>

#include <cuda_fp8.h>

#if defined(__CUDACC__)
#define FSO_AC_HD __host__ __device__ __forceinline__
#else
#define FSO_AC_HD inline
#endif

constexpr int kFsoActivationContractVersion = 1;

FSO_AC_HD uint32_t fso_float_as_uint(float f)
{
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

FSO_AC_HD float fso_uint_as_float(uint32_t u)
{
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

FSO_AC_HD float fso_div_rn(float a, float b)
{
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

FSO_AC_HD float fso_mul_rn(float a, float b)
{
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

FSO_AC_HD int64_t fso_align(int64_t v, int64_t a)
{
    return (v + a - 1) / a * a;
}

FSO_AC_HD uint32_t fso_fp8x4_from_floats(float v0, float v1, float v2, float v3)
{
    __nv_fp8x2_storage_t const lo = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t const hi = __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

FSO_AC_HD float fso_mx_amax_floor()
{
    return 1e-10f;
}

FSO_AC_HD uint8_t fso_e8m0_from_amax(float amax, float* quant_scale)
{
    float const q_raw = fso_div_rn(448.f, amax);
    float const d_raw = fso_div_rn(1.f, q_raw);
    uint32_t const bits = fso_float_as_uint(d_raw);
    uint32_t const exp_field = (bits >> 23) & 0xFFu;
    uint32_t const has_mantissa = (bits & 0x7FFFFFu) != 0u ? 1u : 0u;
    uint32_t byte = exp_field + has_mantissa;
    byte = byte > 254u ? 254u : byte;
    float const dequant_scale = fso_uint_as_float(byte << 23);
    *quant_scale = byte != 0u ? fso_div_rn(1.f, dequant_scale) : 1.f;
    return static_cast<uint8_t>(byte);
}

FSO_AC_HD uint32_t fso_mx_quantize4(float x0, float x1, float x2, float x3, float quant_scale)
{
    return fso_fp8x4_from_floats(fso_mul_rn(x0, quant_scale), fso_mul_rn(x1, quant_scale),
        fso_mul_rn(x2, quant_scale), fso_mul_rn(x3, quant_scale));
}

FSO_AC_HD uint32_t fso_mx_pack_word(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3)
{
    return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) | (static_cast<uint32_t>(b2) << 16)
        | (static_cast<uint32_t>(b3) << 24);
}

FSO_AC_HD int64_t fso_mx_sf_word_index_sm100(int64_t m, int64_t kp, int64_t k)
{
    int64_t const num_kp = k / 128;
    int64_t const r = m % 128;
    return ((m / 128) * num_kp + kp) * 128 + (r % 32) * 4 + r / 32;
}

FSO_AC_HD int64_t fso_mx_sf_words_sm100(int64_t m, int64_t k)
{
    return fso_align(m, 128) * (k / 128);
}

FSO_AC_HD int64_t fso_mx_sf_word_index_sm120(int64_t m, int64_t kp, int64_t m_pad)
{
    return kp * m_pad + m;
}

FSO_AC_HD int64_t fso_mx_sf_words_sm120(int64_t m, int64_t k)
{
    return fso_align(m, 4) * (k / 128);
}

FSO_AC_HD float fso_bsfp8_amax_floor()
{
    return fso_uint_as_float(0x2EDC0000u);
}

FSO_AC_HD float fso_bsfp8_quant_scale(float amax, float* scale)
{
    float const qs = fso_div_rn(448.f, amax);
    *scale = fso_div_rn(1.f, qs);
    return qs;
}

FSO_AC_HD uint32_t fso_bsfp8_quantize4(float x0, float x1, float x2, float x3, float qs)
{
    return fso_fp8x4_from_floats(fso_mul_rn(x0, qs), fso_mul_rn(x1, qs), fso_mul_rn(x2, qs), fso_mul_rn(x3, qs));
}

FSO_AC_HD int64_t fso_bsfp8_scale_index(int64_t m, int64_t kb, int64_t m_pad)
{
    return kb * m_pad + m;
}

FSO_AC_HD int64_t fso_bsfp8_scales(int64_t m, int64_t k)
{
    return fso_align(m, 4) * (k / 128);
}

#undef FSO_AC_HD
"""


def write_activation_contract_h(path: pathlib.Path) -> pathlib.Path:
    """Write activation_contract.h generated from this module."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != ACTIVATION_CONTRACT_H:
        path.write_text(ACTIVATION_CONTRACT_H, encoding="utf-8")
    return path
