"""SM120 MXFP8 (1x32) & BSFP8 (1x128 / 128x128) quantization re-export hub."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import (
    gather_scale_word_16lanes,
    ldg128_nc,
    shfl_down_u32,
    stg64_u32,
)
from kernels.common.quant_math import (
    abs_max_bf16x4_f32,
    byte_perm,
    e8m0_from_amax,
    e8m0_from_amax_ue8m0,
    fabs_f32,
    float_as_u32,
    fmax_f32,
    fp8_from_float,
    mul_rn_f32,
    pack_4bytes_from_lanes,
    reduce_max_8lanes,
    reduce_max_32lanes,
    shfl_bfly_f32,
    silu2_mul_bf16x2,
    u32_as_float,
)
from kernels.common.sync import pdl_prologue_gated, sync_warp
from .quant_mxfp8_1x32 import (
    _THREADS,
    _WARPS,
    _abs_max_bf16x8_f32,
    _bfind_u32,
    _divmod_u32,
    _fp8x4_from_bf16x4_scaled,
    _fp8x8_from_bf16x8_scaled,
    _ldg64_nc,
    _quantize_1x32_fp32_kernel,
    _quantize_1x32_packed_kernel,
    _reduce_max_16lanes,
    _reduce_max_4lanes,
    _silu_chunk_mul_quantize_1x32_kernel,
    quantize_1x32_fp32_sm120,
    quantize_1x32_packed_sm120,
    silu_chunk_mul_quantize_1x32_sm120,
)
from .quant_bsfp8_repack import (
    _quantize_128x128_kernel,
    _quantize_1x128_fp32_kernel,
    _quantize_1x128_packed_kernel,
    _repack_ue8m0_expand_n_kernel,
    _repack_ue8m0_per_row_kernel,
    quantize_128x128_sm120,
    quantize_1x128_fp32_sm120,
    quantize_1x128_packed_sm120,
    repack_ue8m0_expand_n_sm120,
    repack_ue8m0_per_row_sm120,
)
from .quant_moe_grouped import (
    _ballot_sync_gg,
    _ctz_u32_gg,
    _e8m0_silu_grouped,
    _quantize_1x32_grouped_gather_kernel,
    _sf_idx_gg,
    _shfl_idx_i32_gg,
    _silu_chunk_mul_quantize_1x32_grouped_kernel,
    quantize_1x32_grouped_gather_sm120,
    silu_chunk_mul_quantize_1x32_grouped_sm120,
)
