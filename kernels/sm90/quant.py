"""Hopper (sm_90a) block-FP8 quantization kernel re-export hub.

Never add `from __future__ import annotations` in any file under kernels/.
"""
from .quant_dense import (
    quantize_128x128_sm90,
    quantize_1x128_fallback_lanes_sm90,
    quantize_1x128_fallback_sm90,
    quantize_1x128_lanes_late_sm90,
    quantize_1x128_lanes_sm90,
)
from .quant_moe import (
    quantize_1x128_grouped_gather_sm90,
    quantize_1x128_sorted_gather_pair_sm90,
    quantize_1x128_sorted_gather_token_late_sm90,
    quantize_1x128_sorted_gather_token_sm90,
    silu_chunk_mul_quantize_1x128_grouped_sm90,
    silu_chunk_mul_quantize_1x128_sorted_sm90,
)
from .quant_swiglu import silu_mul_quantize_1x128_sm90
