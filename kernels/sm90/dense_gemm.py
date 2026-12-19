"""Hopper (sm_90a) Dense block-FP8 WGMMA GEMM factory & lazy AOT dispatch hub.

Never add `from __future__ import annotations` in any file under kernels/.
"""
from .dense_normal import make_dense_bsfp8_gemm_sm90
from .dense_swapab import make_dense_bsfp8_swapab_sm90
from .dense_swapab_sxtma import make_dense_bsfp8_swapab_sxtma_sm90
from .dense_swiglu import make_dense_bsfp8_swapab_swiglu_sm90

# =============================================================================
# Lazy Canonical Name Dispatch for build/aot_build.py Workers
# =============================================================================

import re as _re

_RE_NORMAL = _re.compile(
    r"^dense_bsfp8_gemm_(\d+)x(\d+)_c(\d+)x(\d+)_s(\d+)(_2s)?(_noepi|_bgelu)?_sm90$"
)
_RE_SWAPAB_C1 = _re.compile(
    r"^dense_bsfp8_gemm_swapab_(\d+)x(\d+)_s(\d+)(_noepi)?(_sxtma)?_sm90$"
)
_RE_SPLITK1 = _re.compile(
    r"^dense_bsfp8_gemm_swapab_splitk_t(\d+)_c(\d+)_s(\d+)(_2cta)?(_noepi)?_sm90$"
)
_RE_SPLITK2 = _re.compile(
    r"^dense_bsfp8_gemm_swapab_splitk2_(th|wh)_t(\d+)_c(\d+)_s(\d+)(_noepi)?(_sxtma)?_sm90$"
)
_RE_SWAPAB_SWIGLU = _re.compile(
    r"^dense_bsfp8_gemm_swapab_(swiglu|pair)_128x(\d+)_s(\d+)_sm90$"
)


# Swap-AB kernels built from the per-stage SX TMA factory (cb8feed): kernels that are new in cb8feed (64x40), whose
# cb8feed stage count (th_t128_c{5,6}_s7) only fits with the small per-stage SX buffer, or that measured faster in
# the cb8feed design on H200 (th_t96_c3: wo / gdn_out_proj M=96, runs/perf/revert_sm90/OFFICIAL_SUMMARY.md). Host: _ops/dense/sm90.py passes
# these the 2D col-major SA view; build/manifest_sm90.py gives them the 2D fake argument.
_SXTMA_SWAPAB_NAMES = frozenset((
    "dense_bsfp8_gemm_swapab_64x40_s8_sm90",
    "dense_bsfp8_gemm_swapab_splitk2_th_t128_c5_s7_sm90",
    "dense_bsfp8_gemm_swapab_splitk2_th_t128_c6_s7_sm90",
    "dense_bsfp8_gemm_swapab_splitk2_th_t96_c3_s8_sm90",
))


def __getattr__(name: str):
    m = _RE_SWAPAB_SWIGLU.match(name)
    if m:
        return make_dense_bsfp8_swapab_swiglu_sm90(
            BLOCK_N=int(m.group(2)),
            NUM_STAGES=int(m.group(3)),
            FUSED=(m.group(1) == "swiglu"),
        )
    m = _RE_NORMAL.match(name)
    if m:
        return make_dense_bsfp8_gemm_sm90(
            BM=int(m.group(1)),
            BN=int(m.group(2)),
            CLUSTER_M=int(m.group(3)),
            CLUSTER_N=int(m.group(4)),
            NUM_STAGES=int(m.group(5)),
            TWO_SETS=(m.group(6) is not None),
            ENABLE_EPILOGUE=(m.group(7) != "_noepi"),
            BIAS_GELU_ONLY=(m.group(7) == "_bgelu"),
        )
    swapab_factory = make_dense_bsfp8_swapab_sxtma_sm90 if name in _SXTMA_SWAPAB_NAMES else make_dense_bsfp8_swapab_sm90
    if name.endswith("_sxtma_sm90"):
        # large-K twin of a restored kernel: same tile, cb8feed per-stage SX TMA design, distinct symbol name
        def swapab_factory(**kw):
            return make_dense_bsfp8_swapab_sxtma_sm90(NAME_SUFFIX="_sxtma", **kw)
    m = _RE_SWAPAB_C1.match(name)
    if m:
        bw = int(m.group(1))
        return swapab_factory(
            BLOCK_T=int(m.group(2)),
            NUM_MATH_WGS=2 if bw == 128 else 1,
            CLUSTER_C=1,
            NUM_STAGES=int(m.group(3)),
            WEIGHT_HALVES=(bw == 128),
            ONE_CTA_PER_SM=False,
            ENABLE_EPILOGUE=(m.group(4) is None),
        )
    m = _RE_SPLITK1.match(name)
    if m:
        return swapab_factory(
            BLOCK_T=int(m.group(1)),
            NUM_MATH_WGS=1,
            CLUSTER_C=int(m.group(2)),
            NUM_STAGES=int(m.group(3)),
            WEIGHT_HALVES=False,
            ONE_CTA_PER_SM=(m.group(4) is None),
            ENABLE_EPILOGUE=(m.group(5) is None),
        )
    m = _RE_SPLITK2.match(name)
    if m:
        return swapab_factory(
            BLOCK_T=int(m.group(2)),
            NUM_MATH_WGS=2,
            CLUSTER_C=int(m.group(3)),
            NUM_STAGES=int(m.group(4)),
            WEIGHT_HALVES=(m.group(1) == "wh"),
            ONE_CTA_PER_SM=True,
            ENABLE_EPILOGUE=(m.group(5) is None),
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
