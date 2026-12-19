"""SM100/SM103 Grouped MoE MXFP8 AOT kernel & routing re-export hub."""
from __future__ import annotations
from typing import Optional, Tuple
import cuda.bindings.driver as _cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Boolean, Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync
from kernels.common.quant_math import (
    e8m0_from_amax_ue8m0,
    fabs_f32,
    fmax_f32,
    fp8x4_from_floats,
    mul_rn_f32,
)
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_common import (
    _Sm100BlockScaledGemmCommon,
)
from .moe_ptx import (
    _atom_add_acq_rel_gpu_s32,
    _atom_add_relaxed_gpu_s32,
    _atom_add_release_gpu_s32,
    _bf16_u16_from_f32,
    _bf16x2_pack_f32,
    _fast_divmod_pos,
    _fence_acq_rel_gpu,
    _fence_proxy_async_global,
    _fp8_from_float,
    _ld_acquire_gpu_s32,
    _ld_relaxed_gpu_s32,
    _nanosleep,
    _popc_ballot_ne_neg1,
    _red_add_release_gpu_u32,
    _redux_max_nonneg_f32,
    _shfl_idx_f32,
    _shfl_idx_i32,
    _shfl_up_i32_moe,
    _shfl_xor_f32,
    _shfl_xor_i32,
    _silu_tanh_f32,
    _sm100_atom_word_index,
    _st_global_cs_v4_u32,
    _st_global_v4_u32,
    _st_release_gpu_s32,
    _tma_l2_evict_first,
    _tma_l2_evict_last,
    _tma_l2_evict_normal,
    _wait_deferred_draw_or_exhausted,
    _wait_fc1_done,
)
from .moe_slot import Sm100MoESlotGemm
from .moe_fused_fc1_fc2 import Sm100MoEFusedFc1Fc2Gemm
from .moe_prefill import Sm100MoEPrefillGemm
from .moe_aot_entries import (
    make_sm100_moe_fused_fc1_fc2_aot,
    make_sm100_moe_prefill_aot,
    make_sm100_moe_slot_aot,
    sm100_moe_fused_fc1_fc2,
    sm100_moe_fused_fc1_fc2_fp4,
    sm100_moe_prefill_128x128_plain,
    sm100_moe_prefill_128x128_plain_fp4,
    sm100_moe_prefill_128x128_swiglu,
    sm100_moe_prefill_128x128_swiglu_fp4,
    sm100_moe_prefill_128x192_plain,
    sm100_moe_prefill_128x192_plain_fp4,
    sm100_moe_prefill_128x192_swiglu,
    sm100_moe_prefill_128x192_swiglu_fp4,
    sm100_moe_prefill_128x256_plain,
    sm100_moe_prefill_128x256_plain_fp4,
    sm100_moe_prefill_128x256_swiglu,
    sm100_moe_prefill_128x256_swiglu_fp4,
    sm100_moe_slot_plain,
    sm100_moe_slot_plain_fp4,
    sm100_moe_slot_swiglu,
    sm100_moe_slot_swiglu_fp4,
)
from .moe_compact_t256 import (
    _COMPACT_T256_THREADS,
    _block_excl_scan3_256,
    _fill_neg1_i32_vec_moe,
    _moe_routing_compact_small_pdl_sm100_kernel,
    _moe_routing_compact_t256_sm100_kernel,
    _warp_incl_scan_i32_moe,
    moe_build_routing_compact_small_pdl_se_sm100,
    moe_build_routing_compact_small_pdl_sm100,
    moe_build_routing_compact_t256_se_sm100,
    moe_build_routing_compact_t256_sm100,
)
