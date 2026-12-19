"""SM120 Non-Paged MXFP8 Prefill Attention (d32..d256) re-export hub."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import (
    fence_mbarrier_init_release,
    ldg32_nc,
    ldmatrix_x4,
    lds128,
    lds_f32,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    sts32,
    sts_f32,
)
from kernels.common.mma_sm120 import (
    ex2_approx_f32,
    f32x2_to_bf16x2,
    mma_m16n8k32_mxf8_f32,
)
from kernels.common.quant_math import (
    add_rn_f32x2,
    byte_perm,
    div_rn_f32,
    fma_rn_f32x2,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32,
    mul_rn_f32x2,
    shfl_bfly_f32,
    u32_as_float,
)
from kernels.common.sync import (
    fence_proxy_async_cta,
    pdl_launch_dependents_fence,
    pdl_wait_fence,
)
from .attn_prefill_ptx import (
    _BR,
    _NUM_WARPS,
    _P_EXP_BIAS_F32,
    _P_SCALE_F32,
    _P_SCALE_UE8M0,
    _THREADS,
    _THREADS_D256,
    _bar_arrive_3_256,
    _bar_sync_3_256,
    _cp_async_cg_16_u32,
    _ex2_approx_f32_ord,
    _fp8x4_from_floats_ord,
    _inv_l_p256_f32,
    _issue_kv_stage_ptrs,
    _ldg_nc_u16,
    _ldg_nc_u8,
    _lds64_f32,
    _live_i32,
    _live_u32,
    _no_ifcvt_fence,
    _pack_p_reg_to_a,
    _shfl_idx_u32_sync,
    _softmax_pair_f32x2_to_fp8_ord,
    _softmax_pair_to_fp8_ord,
    _stg128_cs_u32,
    _sts64_f32,
    _swizzle_off,
    _syncwarp,
    _warp_any_gt_075_pair,
    _warp_any_ne_one_pair,
    _wg_barrier_128,
    _wg_merge_alpha_f32,
    _zero_shared_16_u32,
)
from .attn_prefill_d128 import (
    _mxfp8_attn_fwd_kernel,
    mxfp8_attn_fwd_d128_sm120,
    mxfp8_attn_fwd_d32_sm120,
    mxfp8_attn_fwd_d64_sm120,
)
from .attn_prefill_d256 import (
    _mxfp8_attn_fwd_d256_kernel,
    _tma_load_k_d256,
    _tma_load_v_d256,
    mxfp8_attn_fwd_d256_sm120,
)
