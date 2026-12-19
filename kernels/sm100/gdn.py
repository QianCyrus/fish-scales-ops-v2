"""SM100 Gated Delta Network (GDN) decode & causal Conv1D re-export hub."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from kernels.common.mma_sm120 import f32x2_to_bf16x2, fma_rn_f32
from kernels.common.quant_math import (
    div_rn_f32,
    float_as_u32,
    mul_rn_f32,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import pdl_prologue_gated, sync_warp
from kernels.sm120.moe_glue import (
    _cluster_arrive,
    _cluster_ctarank,
    _cluster_wait,
    _exp_f32,
    _mapa_shared_cluster_u32,
    shfl_bfly_f32,
)
from .gdn_decode import (
    _CONV_TILE_C,
    _HEAD_DIM,
    _LN2,
    _bf16_u16_to_f32,
    _decay_f32,
    _f32_to_bf16_u16,
    _ldg_cs_v4_u32_addr,
    _ldg_f32_addr,
    _ldg_i32_addr,
    _ldg_i64_addr,
    _ldg_nc_v4_u32_addr,
    _ldg_u16_addr,
    _ldg_v2_u32_addr,
    _ldg_v4_u32_addr,
    _lds_cluster_f32,
    _lg2_approx_f32,
    _load_bf16_or_f32,
    _load_state_idx,
    _make_gdn_decode_kernel,
    _ptr_to_u64,
    _reduce_sum_w16,
    _reduce_sum_w32,
    _reduce_sum_w32_pair,
    _shfl_bfly_f32_w16,
    _sigmoid_f32,
    _silu_f32,
    _softplus_f32,
    _sqrt_rn_f32,
    _stg_cs_v4_u32_addr,
    _stg_u16_addr,
    _stg_v4_u32_addr,
    sm100_gdn_decode_bf16_plain,
    sm100_gdn_decode_bf16_rmsnorm,
    sm100_gdn_decode_bf16_rmsnorm_c4,
    sm100_gdn_decode_fp32_plain,
    sm100_gdn_decode_fp32_rmsnorm,
    sm100_gdn_decode_fp32_rmsnorm_c4,
)
from .gdn_conv1d import (
    _conv_pair_step,
    _sm100_gdn_conv1d_update_kernel,
    sm100_gdn_conv1d_update,
)
