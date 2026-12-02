/*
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
