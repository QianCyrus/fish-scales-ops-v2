"""SM120 Grouped MoE MXFP4-weight x MXFP8-activation kernel re-export hub."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import (
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    ldmatrix_x4,
    lds32,
    lds_f32,
    mbarrier_arrive_u32,
    mbarrier_expect_tx_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    named_barrier_sync,
    stg64_u32,
    stg128_u32,
    sts32,
    sts_f32,
)
from kernels.common.mma_sm120 import (
    f32x2_to_bf16x2,
    fp4_ldsm_constants as _fp4_ldsm_constants,
    mma_m16n8k32_mxf8_f32,
    mma_m16n8k32_mxf8_mxf4_f32,
    unpack_ldsm_fp4_n8k32,
)
from kernels.common.quant_math import (
    e8m0_from_amax_ue8m0,
    fabs_f32,
    fmax_f32,
    fp8x4_from_scaled_f32,
    shfl_bfly_f32,
    shfl_idx_u32,
)
from kernels.common.sync import (
    fence_proxy_async_cta,
    pdl_launch_dependents_fence,
    sync_warp,
    pdl_wait_fence,
)
from kernels.sm120.moe_grouped import (
    _MAX_GROUPS,
    _bfind_u32_g,
    _build_tile_prefix,
    _decode_tile_id,
    _l2_evict_first_policy,
    _l2_evict_last_policy,
    _lookup_group_from_m_tile,
    _transpose_2x4_bf16x2_u32,
    _transpose_4x4_bf16x2_u32,
)
from .moe_mxfp4_prefill import (
    _dispatch_prefill_stage,
    _issue_prefill_full_stage,
    _ldg32_nc,
    _load_b2_fp4_n16k32,
    _load_b4_fp4_n32k32,
    _load_sa_tail,
    _mma_row4,
    _moe_grouped_prefill_body,
    _moe_mma_step,
    _prefill_compute_bk128,
    _prefill_compute_bk128_regs,
    _store_bf16_row_stg128,
    _store_bf16_row_stg64,
    _swiglu_bn128_1mi_epilogue,
    _swiglu_bn128_2mi_epilogue,
    _swiglu_bn256_mi2_epilogue,
    _swiglu_bn256_store_row,
    _swiglu_f32,
    _swiglu_quant_store_row_bn128,
    _zero_sf_smem_moe,
)
from .moe_mxfp4_tma_ws import (
    _dispatch_tma_stage_3d,
    _issue_tma_stage_3d,
    _make_tma_layouts_2d,
    _moe_grouped_tma_ws_body,
    _tma_dec_compute_bk128,
)
from .moe_mxfp4_entries import (
    _launch_moe_3d_fp4_bf16,
    _launch_moe_3d_fp4_swiglu,
    _moe_grouped_3d_fp4_bf16_kernel,
    _moe_grouped_3d_fp4_swiglu_kernel,
    _moe_grouped_prefill_fp4_bf16_kernel,
    _moe_grouped_prefill_fp4_swiglu_kernel,
    moe_grouped_bf16_dec16x128_sm120_fp4,
    moe_grouped_bf16_dec16x128s4_sm120_fp4,
    moe_grouped_bf16_decode_sm120_fp4,
    moe_grouped_bf16_pf64_sm120_fp4,
    moe_grouped_bf16_pf64x256_sm120_fp4,
    moe_grouped_compact_bf16_sm120_fp4,
    moe_grouped_compact_swiglu_sm120_fp4,
    moe_grouped_masked_bf16_sm120_fp4,
    moe_grouped_masked_swiglu_sm120_fp4,
    moe_grouped_swiglu_dec16x128_sm120_fp4,
    moe_grouped_swiglu_decode_sm120_fp4,
    moe_grouped_swiglu_pf64_sm120_fp4,
    moe_grouped_swiglu_pf64x256_sm120_fp4,
)
