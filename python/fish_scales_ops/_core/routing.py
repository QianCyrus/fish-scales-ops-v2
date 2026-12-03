"""Thin host router for fish-scales-ops (Parameterized Hybrid Routing).

Host responsibilities are strictly bounded to:
1. Reading declarative thresholds from tuned/<arch>.json
2. Selecting at most one kernel family when structurally distinct (e.g. small-M decode vs general GEMM)
3. Packing runtime RouteParams scalars (including batch_invariant > force_route priority)
4. Computing grid bounds from DeviceContext.sm_count

All shape- and data-dependent decisions (split-K, scatter vs pair, tile scheduling)
are parameterized via tuned/<arch>.json and executed inside AOT kernels.
"""
from __future__ import annotations

import sys
from typing import Any

from .config import get_config, log_stderr
from .device_ctx import DeviceContext
from .loader import get_tuning_table

_BI_FORCE_WARNED = False


def resolve_force_and_bi(
    family_cfg: dict[str, Any],
    force_override: int = -1,
    *,
    arch_major: int = 12,
) -> tuple[int, int]:
    """Enforce precedence: batch_invariant wins over force_route with one stderr warning.

    0.3.0 parity note: FSO_BATCH_INVARIANT=1 is active on sm_90 only in 0.3.0
    (warning-only no-op on sm_100/sm_120, checked by test_batch_invariance.py).
    Setting `"batch_invariant": 1` in tuned/<arch>.json enables batch-invariant
    routing across all families immediately without code changes.
    """
    global _BI_FORCE_WARNED
    cfg = get_config()
    bi_env = cfg.batch_invariant and (arch_major == 9)
    bi = 1 if (bi_env or int(family_cfg.get("batch_invariant", 0)) != 0) else 0
    force = force_override if force_override >= 0 else int(family_cfg.get("force_route", -1))
    if bi and force >= 0:
        if not _BI_FORCE_WARNED:
            _BI_FORCE_WARNED = True
            print(
                "[fso] FSO_BATCH_INVARIANT=1 overrides forced route; falling back to batch-invariant path",
                file=sys.stderr,
                flush=True,
            )
        force = -1
    return bi, force


def quant_pdl_flag(arch_major: int | None = None) -> int:
    cfg = get_config()
    q_cfg = get_tuning_table(arch_major)["families"]["quant"]
    return 1 if (cfg.pdl_enabled and int(q_cfg.get("pdl_enabled", 1)) != 0) else 0


def quant_grid_bound(total_warps: int, ctx: DeviceContext, warps_per_cta: int = 8) -> int:
    """Compute bounded CTA grid size using tuned flat_max_waves / stride_waves."""
    q_cfg = get_tuning_table(ctx.sm_major)["families"]["quant"]
    ctas = max(1, (total_warps + warps_per_cta - 1) // warps_per_cta)
    sm_count = max(1, ctx.sm_count)
    # 2048 threads/SM on Hopper (sm_90) -> 8 resident 256-thread CTAs/SM;
    # 1536-2048 threads/SM on Blackwell (sm_100/sm_120) -> 6 resident 256-thread CTAs/SM.
    ctas_per_sm = 8 if ctx.sm_major == 9 else 6
    wave_ctas = sm_count * ctas_per_sm
    flat_cap = wave_ctas * int(q_cfg["flat_max_waves"])
    if ctas <= flat_cap:
        return ctas
    stride_cap = wave_ctas * int(q_cfg["stride_waves"])
    return min(ctas, stride_cap)


def quant_gather_scatter_mode(
    num_tokens: int,
    topk: int,
    k_groups: int,
    ctx: DeviceContext,
    warps_per_cta: int = 8,
) -> int:
    """Return 1 for token-scatter mode, 0 for pair-space mode (from tuned/<arch>.json + FSO_GATHER_QUANT_ONCE)."""
    cfg = get_config()
    q_cfg = get_tuning_table(ctx.sm_major)["families"]["quant"]
    if cfg.gather_quant_once == 0:
        return 0
    if topk < 2:
        return 0
    if cfg.gather_quant_once == 1:
        return 1
    force = int(q_cfg.get("force_route", -1))
    if force in (0, 1):
        return force
    ctas = (num_tokens * k_groups + warps_per_cta - 1) // warps_per_cta
    min_waves = int(q_cfg["scatter_min_waves"])
    sm_count = max(1, ctx.sm_count)
    ctas_per_sm = 8 if ctx.sm_major == 9 else 6
    flat_cap = sm_count * ctas_per_sm * int(q_cfg["flat_max_waves"])
    use = ctas >= min_waves * sm_count and ctas <= flat_cap
    if use:
        log_stderr(f"quant_gather route=scatter ctas={ctas} sm={sm_count}")
    return 1 if use else 0


def select_dense_family(m: int, n: int, k: int, bf16x: bool, quantized: bool, ctx: DeviceContext) -> str:
    """Single allowed host family selector: small-M decode kernel vs general dense GEMM."""
    if quantized:
        return "sm120.mxfp8"
    cfg = get_config()
    tuning = get_tuning_table(ctx.sm_major)
    bi, _ = resolve_force_and_bi(tuning["families"]["dense_mxfp8"], arch_major=ctx.sm_major)
    if bi != 0 or cfg.has_cascade_force or cfg.smallm_route == "off":
        return "sm120.mxfp8"
    host_sel = tuning["host_family_select"]
    m_max = int(host_sel["smallm_m_max"])
    if m < 1 or m > m_max:
        return "sm120.mxfp8"
    if cfg.smallm_route == "on":
        return "sm120.smallm"
    from .._ops._dense_ops import sm120_smallm_rules_impl

    r = sm120_smallm_rules_impl(m, n, k, max(1, ctx.sm_count))
    return "sm120.smallm" if r[1 if bf16x else 0] else "sm120.mxfp8"
