"""Hopper (sm_90a) MoE grouped block-FP8 WGMMA GEMM factory & lazy AOT dispatch hub.

Never add `from __future__ import annotations` in any file under kernels/.
"""
import re as _re

from .moe_contig_2wg import make_moe_contig_2wg_sm90
from .moe_contig_gateup import make_moe_contig_swapab_gateup_sm90
from .moe_contig_split import make_moe_contig_swapab_swiglu_split_sm90
from .moe_contig_swapab import make_moe_contig_swapab_sm90
from .moe_grouped_normal import make_moe_grouped_normal_sm90

# Lazy Canonical Name Dispatch for build/aot_build.py Workers
# =============================================================================

_RE_NORMAL = _re.compile(r"^moe_grouped_(masked|contig)_(\d+)x(\d+)_s(\d+)_sm90$")
_RE_2WG = _re.compile(r"^moe_contig_2wg(_swiglu)?_64x128_s(\d+)_sm90$")
_RE_SWAPAB = _re.compile(r"^moe_contig_swapab_128x(\d+)_s(\d+)_c(\d+)_sm90$")
_RE_SWAPAB_GU = _re.compile(r"^moe_contig_swapab_(pair|swiglu)_128x(\d+)_s(\d+)_c(\d+)_sm90$")
_RE_SWAPAB_SPLIT = _re.compile(r"^moe_contig_swapab_swiglu_split_64x(\d+)_s(\d+)_sm90$")


def __getattr__(name: str):
    m = _RE_NORMAL.match(name)
    if m:
        bm, bn, ns = int(m.group(2)), int(m.group(3)), int(m.group(4))
        return make_moe_grouped_normal_sm90(
            BM=bm, BN=bn, NUM_STAGES=ns,
            MODE="masked" if m.group(1) == "masked" else "contiguous",
            TWO_SETS=(bm == 64),
        )
    m = _RE_2WG.match(name)
    if m:
        return make_moe_contig_2wg_sm90(
            FUSED_SWIGLU=(m.group(1) is not None),
            NUM_STAGES=int(m.group(2)),
        )
    m = _RE_SWAPAB.match(name)
    if m:
        bn, ns, ctas = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return make_moe_contig_swapab_sm90(
            BLOCK_N=bn, NUM_STAGES=ns, CTAS_PER_SM=ctas,
            TWO_SETS=(ctas == 1),
        )
    m = _RE_SWAPAB_GU.match(name)
    if m:
        return make_moe_contig_swapab_gateup_sm90(
            BLOCK_N=int(m.group(2)),
            FUSED_SWIGLU=(m.group(1) == "swiglu"),
            NUM_STAGES=int(m.group(3)),
            CTAS_PER_SM=int(m.group(4)),
        )
    m = _RE_SWAPAB_SPLIT.match(name)
    if m:
        return make_moe_contig_swapab_swiglu_split_sm90(
            BLOCK_N=int(m.group(1)),
            NUM_STAGES=int(m.group(2)),
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
