"""SM100 MoE routing, top-k, DSMEM cluster8, and vectorized combine re-export hub."""
from typing import Optional
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from kernels.common.mma_sm120 import f32x2_to_bf16x2
from kernels.common.quant_math import (
    div_rn_f32,
    fmax_f32,
    mul_rn_f32,
    reduce_max_32lanes,
    u32_as_float,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import pdl_launch_dependents_fence, pdl_prologue_gated
from kernels.sm100.quant import (
    _ldg_v2_u32_addr,
    _ldg_v4_u32,
    _ldg_v4_u32_addr,
    _stg_v4_u32,
)
from kernels.sm120.moe_glue import (
    _COMPACT_CTA_THREADS,
    _COMPACT_SMALL_THREADS,
    _MAX_GROUPS,
    _ROUTER_THREADS,
    _ROUTER_WARPS,
    _block_excl_scan_1024,
    _emit_problem_shapes,
    _emit_ptr_arrays_set,
    _exp_f32,
    _f16_u16_to_f32,
    _reduce_sum_32lanes,
    _shfl_bfly_i32,
    _shfl_idx_f32,
    _shfl_idx_i32,
    _shfl_idx_u32_local,
    _shfl_up_i32,
    shfl_bfly_f32,
)
from .moe_glue_compact import (
    _accum_bf16x8_f32x2,
    _ballot_ge0_8,
    _block_excl_scan1_256_glue,
    _block_excl_scan3_256_glue,
    _fill_neg1_i32_vec_glue,
    _fill_zero_f32_vec_glue,
    _fma_bf16x2_f32x2,
    _ldg4_v4_u32_rows,
    _ldg_nc_f32,
    _ldg_nc_i32,
    _max_zero_i32,
    _moe_routing_compact_cta_sm100_kernel,
    _moe_routing_compact_small_sm100_kernel,
    _warp_incl_scan_i32_glue,
    moe_build_routing_compact_se_sm100,
    moe_build_routing_compact_sm100,
    moe_build_routing_compact_small_se_sm100,
    moe_build_routing_compact_small_sm100,
)
from .moe_glue_topk import (
    _make_topk_reg_sm100,
    _moe_topk_f32_reg128_sm100_k,
    _moe_topk_f32_reg256_sm100_k,
    _moe_topk_from_logits_f32_sm100_kernel,
    _moe_topk_from_logits_u16_sm100_kernel,
    _moe_topk_u16_reg128_sm100_k,
    _moe_topk_u16_reg256_sm100_k,
    _router_token_select_and_write_sm100,
    moe_topk_from_logits_f32_reg128_sm100,
    moe_topk_from_logits_f32_reg256_sm100,
    moe_topk_from_logits_f32_sm100,
    moe_topk_from_logits_u16_reg128_sm100,
    moe_topk_from_logits_u16_reg256_sm100,
    moe_topk_from_logits_u16_sm100,
)
from .moe_glue_cluster8 import (
    _ld_shared_cluster_i32,
    _moe_routing_compact_cluster8_sm100_kernel,
    moe_build_routing_compact_cluster8_se_sm100,
    moe_build_routing_compact_cluster8_sm100,
)
from .moe_glue_combine import (
    _COMBINE_SM100_THREADS,
    _combine_accum_slot,
    _decode_combine_tile,
    _moe_build_slot_tiles_sm100_kernel,
    _moe_combine_sm100_kernel,
    moe_build_slot_tiles_sm100,
    moe_combine_se_sm100,
    moe_combine_sm100,
)
from .moe_glue_fused_topk import (
    _FUSED_C8_PAIR_CAP,
    _FUSED_CTA_PAIR_CAP,
    _FUSED_TOPK_THREADS,
    _FUSED_TOPK_WARPS,
    _emit_fused_routing_meta_256,
    _fused_warp_topk_e256,
    _make_topk_routing_cluster8_sm100,
    _make_topk_routing_cta_sm100,
    _moe_topk_routing_cluster8_f32_sm100_k,
    _moe_topk_routing_cluster8_u16_sm100_k,
    _moe_topk_routing_cta_f32_sm100_k,
    _moe_topk_routing_cta_u16_sm100_k,
    _u16_to_sort_key,
    _u32_max,
    moe_topk_routing_compact_cluster8_f32_sm100,
    moe_topk_routing_compact_cluster8_u16_sm100,
    moe_topk_routing_compact_cta_f32_sm100,
    moe_topk_routing_compact_cta_u16_sm100,
)
