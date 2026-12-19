"""SM100 Swap-AB DSMEM Split-K & Persistent small-M dense GEMM re-export hub."""
from __future__ import annotations
from typing import Optional, Tuple
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Boolean, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync
from kernels.sm100.epi_math_f32x2 import gelu_erf_pair_f32x2
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_common import (
    _Sm100BlockScaledGemmCommon,
    _fso_add_rn,
    _fso_bias_term,
    _fso_clamp_index,
    _fso_gelu_erf,
)
from kernels.sm100._vendor.flashinfer_sm100_blockscaled.dense_blockscaled_gemm_sm100_splitk import (
    _SplitKOneTileScheduler,
    _store_shared_remote_v4,
)
from .smallm_splitk import (
    Sm100SwapABSplitKGemm,
    _tma_l2_evict_first,
    _tma_l2_evict_last,
    _tma_l2_evict_normal,
)
from .smallm_persistent import (
    Sm100SwapABPersistentGemm,
    make_persistent_entry,
    make_splitk_entry,
    sm100_sk_128x16_s2_epi,
    sm100_sk_128x16_s2_epi_fp4,
    sm100_sk_128x16_s2_id,
    sm100_sk_128x16_s2_id_fp4,
    sm100_sk_128x16_s4_epi,
    sm100_sk_128x16_s4_epi_fp4,
    sm100_sk_128x16_s4_id,
    sm100_sk_128x16_s4_id_fp4,
    sm100_sk_128x32_s2_epi,
    sm100_sk_128x32_s2_epi_fp4,
    sm100_sk_128x32_s2_id,
    sm100_sk_128x32_s2_id_fp4,
    sm100_sk_128x32_s4_epi,
    sm100_sk_128x32_s4_epi_fp4,
    sm100_sk_128x32_s4_id,
    sm100_sk_128x32_s4_id_fp4,
    sm100_sk_128x64_s2_biasres,
    sm100_sk_128x64_s2_epi,
    sm100_sk_128x64_s2_epi_fp4,
    sm100_sk_128x64_s2_id,
    sm100_sk_128x64_s2_id_fp4,
    sm100_sk_128x64_s4_biasres,
    sm100_sk_128x64_s4_epi,
    sm100_sk_128x64_s4_epi_fp4,
    sm100_sk_128x64_s4_id,
    sm100_sk_128x64_s4_id_fp4,
    sm100_sk_128x8_s2_epi,
    sm100_sk_128x8_s2_epi_fp4,
    sm100_sk_128x8_s2_id,
    sm100_sk_128x8_s2_id_fp4,
    sm100_sk_128x8_s4_epi,
    sm100_sk_128x8_s4_epi_fp4,
    sm100_sk_128x8_s4_id,
    sm100_sk_128x8_s4_id_fp4,
    sm100_sp_128x16_epi,
    sm100_sp_128x16_epi_fp4,
    sm100_sp_128x16_id,
    sm100_sp_128x16_id_fp4,
    sm100_sp_128x32_epi,
    sm100_sp_128x32_epi_fp4,
    sm100_sp_128x32_id,
    sm100_sp_128x32_id_fp4,
    sm100_sp_128x64_epi,
    sm100_sp_128x64_epi_fp4,
    sm100_sp_128x64_id,
    sm100_sp_128x64_id_fp4,
    sm100_sp_128x8_epi,
    sm100_sp_128x8_epi_fp4,
    sm100_sp_128x8_id,
    sm100_sp_128x8_id_fp4,
    sm100_sp_256x128_c2x1_epi,
    sm100_sp_256x128_c2x1_id,
    sm100_sp_256x64_c2x1_epi,
    sm100_sp_256x64_c2x1_id,
)
