"""SM100 block-scaled Peak-MFU & Quantized-Out dense GEMM re-export hub."""
from __future__ import annotations
from typing import Optional, Tuple
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Boolean, Float32, Int32, Int64, Uint32
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import CacheEvictionPriority
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from kernels.common.epilogue import cp_async16, lds128
from kernels.common.quant_math import (
    fabs_f32,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32,
    unpack_bf16x2_to_f32_pair,
)
from kernels.sm100.epi_math_f32x2 import add_rn_f32x2, gelu_erf_pair_f32x2, mul_rn_f32x2
from kernels.sm100.quant import _fast_ue8m0_from_bf16_amax, _stg_v4_u32, sm100_atom_word_index
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_common import (
    _fso_add_rn,
    _fso_bias_term,
    _fso_clamp_index,
    _fso_gelu_erf,
)
from .bs_gemm_peak import Sm100PeakGemm, make_peak_gemm_entry
from .bs_gemm_qout import (
    Sm100QuantizedOutGemm,
    make_quant_out_entry,
    sm100_peak_128x128_c1x1_bias,
    sm100_peak_128x128_c1x1_epi,
    sm100_peak_128x128_c1x1_epi_fp4,
    sm100_peak_128x128_c1x1_id,
    sm100_peak_128x128_c1x1_id_fp4,
    sm100_peak_128x192_c1x1_bias,
    sm100_peak_128x192_c1x1_epi,
    sm100_peak_128x192_c1x1_epi_fp4,
    sm100_peak_128x192_c1x1_id,
    sm100_peak_128x192_c1x1_id_fp4,
    sm100_peak_128x256_c1x1_id,
    sm100_peak_128x256_c1x1_id_fp4,
    sm100_peak_128x64_c1x1_bias,
    sm100_peak_128x64_c1x1_epi,
    sm100_peak_128x64_c1x1_epi_fp4,
    sm100_peak_128x64_c1x1_id,
    sm100_peak_128x64_c1x1_id_fp4,
    sm100_peak_256x128_c2x1_np_id,
    sm100_peak_256x128_c2x1_st_bias,
    sm100_peak_256x128_c2x1_st_epi,
    sm100_peak_256x128_c2x1_st_epi_fp4,
    sm100_peak_256x128_c2x1_st_id,
    sm100_peak_256x128_c2x1_st_id_fp4,
    sm100_peak_256x128_c2x1_st_sw4_id,
    sm100_peak_256x128_c2x2_np_id,
    sm100_peak_256x128_c4x1_st_id,
    sm100_peak_256x128_k256_c2x1_sw4_id,
    sm100_peak_256x192_c2x1_bias,
    sm100_peak_256x192_c2x1_epi,
    sm100_peak_256x192_c2x1_epi_fp4,
    sm100_peak_256x192_c2x1_id,
    sm100_peak_256x192_c2x1_id_fp4,
    sm100_peak_256x192_k256_c2x1_epi,
    sm100_peak_256x192_k256_c2x1_id,
    sm100_peak_256x256_c2x1_clc_sw4_epi,
    sm100_peak_256x256_c2x1_clc_sw4_epi_fp4,
    sm100_peak_256x256_c2x1_clc_sw4_id,
    sm100_peak_256x256_c2x1_clc_sw4_id_fp4,
    sm100_peak_256x256_c2x1_np_id,
    sm100_peak_256x256_c2x1_ns_clc_sw8_id,
    sm100_peak_256x256_c2x1_ns_nm4_id,
    sm100_peak_256x256_c2x1_ns_sw1_id,
    sm100_peak_256x256_c2x1_st_sw1_id,
    sm100_peak_256x256_c2x1_st_sw4_id,
    sm100_peak_256x256_c2x1_st_sw8_id,
    sm100_peak_256x256_c2x1_st_sw8_id_fp4,
    sm100_peak_256x256_c2x2_st_nm_id,
    sm100_peak_256x64_c2x1_bias,
    sm100_peak_256x64_c2x1_epi,
    sm100_peak_256x64_c2x1_id,
    sm100_qout_128x128_c1x1,
    sm100_qout_128x128_c1x1_fp4,
    sm100_qout_128x192_c1x1,
    sm100_qout_128x64_c1x1,
    sm100_qout_128x64_c1x1_fp4,
    sm100_qout_256x128_c2x1,
    sm100_qout_256x128_c2x1_fp4,
)
