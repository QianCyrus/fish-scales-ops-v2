"""SM120 PCIe BAR1 P2P AllReduce / ReduceScatter & Fused MoE Combine re-export hub."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import ldg128_nc, stg128_u32
from kernels.common.mma_sm120 import f32x2_to_bf16x2, fma_rn_f32
from kernels.common.quant_math import (
    add_rn_f32x2,
    div_rn_f32,
    fma_rn_f32x2,
    mul_rn_f32x2,
    shfl_bfly_f32,
    unpack_bf16x2_to_f32_pair,
)
from kernels.common.sync import pdl_launch_dependents_fence, pdl_wait_fence, sync_warp
from .comm_p2p_primitives import (
    _BLOCK_THREADS,
    _HALF_THREADS,
    _HALF_WARPS,
    _NUM_WARPS,
    _SELFTEST_ACK_BASE,
    _SELFTEST_MAGIC,
    _apply_post_bias_bf16x8,
    _bar_sync_named,
    _combine_row_vec,
    _consumer_inv_rms_4warps,
    _cta_inv_rms_8warps,
    _fence_acq_rel_sys,
    _globaltimer_u64,
    _ld_acquire_sys_u32,
    _ld_global_cg_u32,
    _ld_global_cg_v4_u32,
    _ld_global_u32,
    _norm_pair_bf16x2,
    _p2p_selftest_sm120_kernel,
    _p2p_signal_peer_full,
    _p2p_signal_peer_producers,
    _poll_flag_single_thread,
    _rank_ordered_reduce_bf16x8,
    _rank_sum_pair_bf16x2,
    _rmsnorm_row_consumer_4w,
    _rmsnorm_store_single_pass,
    _selftest_pattern,
    _sqrt_rn_f32,
    _st_global_cs_u32,
    _st_global_cs_v4_u32,
    _st_global_u32,
    _st_relaxed_sys_u32,
    _st_release_sys_u32,
    _trap_device,
    _u32_ge_wrap,
    _warp_sum_f32,
    p2p_selftest_sm120,
)
from .comm_p2p_allreduce import (
    _moe_combine_p2p_core_kernel,
    _p2p_allreduce_core_kernel,
    moe_combine_p2p_rmsnorm_sm120,
    moe_combine_p2p_sm120,
    p2p_allreduce_rmsnorm_sm120,
    p2p_allreduce_sm120,
)
