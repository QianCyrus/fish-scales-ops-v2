"""SM120 Dense MXFP4-weight x MXFP8-activation GEMM re-export hub."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
from kernels.common.epilogue import (
    apply_dense_epilogue_pair,
    bf16_u16_to_f32,
    cp_async_bulk_1d,
    fence_mbarrier_init_release,
    gather_scale_word_16lanes,
    l2_evict_first_policy,
    l2_evict_last_policy,
    ldmatrix_x4,
    lds32,
    lds64,
    lds128,
    mbarrier_arrive_expect_tx_u32,
    mbarrier_arrive_u32,
    mbarrier_init_u32,
    mbarrier_wait_u32,
    min_i32,
    named_barrier_sync,
    quantize_8f32_to_fp8x8,
    stg128_u32,
    stg64_f32,
    stg64_u32,
    sts32,
    swizzle_tile_mn,
)
from kernels.common.mma_sm120 import (
    f32x2_to_bf16x2,
    fp4_ldsm_constants as _fp4_ldsm_constants,
    mma_m16n8k32_mxf8_mxf4_f32,
    unpack_ldsm_fp4_n8k32,
)
from kernels.common.quant_math import u32_as_float, unpack_bf16x2_to_f32_pair
from kernels.common.sync import fence_proxy_async_cta, pdl_prologue_gated
from kernels.sm120.dense_mxfp8 import _sk_reduce_peers, _sk_store_partials, _transpose_4x4_bf16x2_u32
from .dense_mxfp4_stages import (
    _THREADS,
    _THREADS_WS5,
    _THREADS_WS9,
    _drain_quant_128x128,
    _epilogue_bf16_32x64,
    _epilogue_bf16_64x64,
    _load_b4_n32k32,
    _make_dense_staged_layout,
    _mma_row4_128,
    _mma_row4_1d,
    _mxfp8_compute_stage_128x128_bk128,
    _mxfp8_compute_stage_128x64_bk128,
    _mxfp8_compute_stage_32x64_fp4_bk128,
    _mxfp8_ws_tma_consumer_128x128_staged,
    _mxfp8_ws_tma_consumer_32x64_fp4_bk128,
    _mxfp8_ws_tma_consumer_64x64_fp4_bk128,
    _mxfp8_ws_tma_producer_128x128_staged,
    _mxfp8_ws_tma_producer_32x64_fp4_bk128,
    _mxfp8_ws_tma_producer_64x64_fp4_bk128,
    _stage_acc_f32_to_smem_128x128,
    _sts64_f32,
    _zero_sf_smem,
)
from .dense_mxfp4_small_tiles import (
    _dense_mxfp8_bf16_128x64_kernel,
    _dense_mxfp8_bf16_32x64_kernel,
    _dense_mxfp8_bf16_64x64_kernel,
    _dense_mxfp8_quant_kernel,
    _dense_mxfp8_splitk_kernel,
    _epilogue_bf16_128x64,
    _launch_dense_mxfp8_bf16_128x64,
    _launch_dense_mxfp8_bf16_32x64,
    _launch_dense_mxfp8_bf16_64x64,
    _launch_dense_mxfp8_quant,
    _launch_dense_mxfp8_splitk,
    _mxfp8_ws_tma_consumer_128x64_staged,
    _mxfp8_ws_tma_producer_128x64_staged,
    dense_mxfp8_bf16_128x64_sm120_fp4,
    dense_mxfp8_bf16_32x64_sm120_fp4,
    dense_mxfp8_bf16_64x64_sm120_fp4,
    dense_mxfp8_quant_sm120_fp4,
    dense_mxfp8_splitk_sm120_fp4,
)
from .dense_mxfp4_large_tiles import (
    _compute_stage_128x128_bk128_contig,
    _compute_stage_256x128_bk64,
    _dense_mxfp8_bf16_256x128_kernel,
    _dense_mxfp8_bf16_kernel,
    _epilogue_reg_bf16_32cols,
    _launch_dense_mxfp8_bf16,
    _launch_dense_mxfp8_bf16_256x128,
    _mma_row4_160,
    _p1_prod_slice,
    _p3_8w_prod_step,
    dense_mxfp8_bf16_256x128_sm120_fp4,
    dense_mxfp8_bf16_sm120_fp4,
)
