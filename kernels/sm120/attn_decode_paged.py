"""SM120 Paged MXFP8 Decode Attention (fixed & dynamic split-K) re-export hub."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import (
    ldg32_nc,
    ldmatrix_x4,
    lds32,
    lds_f32,
    stg64_u32,
    sts32,
    sts_f32,
)
from kernels.common.mma_sm120 import (
    ex2_approx_f32,
    f32_to_bf16_u16,
    f32x2_to_bf16x2,
    mma_m16n8k32_fp8_f32,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import (
    add_rn_f32x2,
    byte_perm,
    div_rn_f32,
    fma_rn_f32x2,
    fmax_f32,
    mul_rn_f32,
    mul_rn_f32x2,
    shfl_bfly_f32,
    u32_as_float,
)
from kernels.common.sync import (
    pdl_launch_dependents_fence,
    pdl_wait_fence,
    sync_warp,
)
from .attn_decode_ptx import (
    _BC,
    _INV_P_SCALE_F32,
    _P_EXP_BIAS_F32,
    _advance_page_cursor,
    _cp_async_cg_16_u32,
    _ctz_u32,
    _inv_l_gtu_f32,
    _issue_decode_kv_stage_ptrs,
    _ldg128_nc_f32,
    _ldg128_nc_u32,
    _ldg128_noalloc_f32,
    _ldg64_nc_f32,
    _ldg64_noalloc_f32,
    _ldg_f32,
    _ldg_nc_f32,
    _ldg_nc_u16,
    _ldg_nc_u8,
    _ldg_noalloc_f32,
    _lds64_f32,
    _mask_smem_16_u32,
    _merge_alpha_gtu_f32,
    _no_ifcvt_fence,
    _pack_p_reg_to_a,
    _popc_u32,
    _shfl_bfly_i32,
    _shfl_idx_f32_sync,
    _shfl_idx_u32_sync,
    _softmax_pair_to_fp8_ord,
    _st_global_u32,
    _st_global_u32_addr,
    _stg128_u32,
    _stg64_noalloc_f32,
    _stg_noalloc_s32,
    _sts64_f32,
    _swizzle_off,
    _v_tail_mask_word,
    _warp_any_eq,
    _warp_any_ne_one_pair,
    _warp_ballot_nz,
    _zero_v_tile_tail_smem_warp,
)
from .attn_decode_core import (
    _MAX_1D_ELEMS,
    _gmem_1d,
    _mxfp8_decode_paged_kernel,
    mxfp8_decode_paged_d128_sm120,
    mxfp8_decode_paged_d256_sm120,
    mxfp8_decode_paged_d32_sm120,
    mxfp8_decode_paged_d64_sm120,
)
from .attn_decode_dyn import (
    _mxfp8_decode_plan_splits_kernel,
    mxfp8_decode_paged_dyn_d128_sm120,
    mxfp8_decode_paged_dyn_d256_sm120,
    mxfp8_decode_paged_dyn_d32_sm120,
    mxfp8_decode_paged_dyn_d64_sm120,
    mxfp8_decode_plan_splits_sm120,
)
