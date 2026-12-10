"""Centralized FSO_* configuration (replaces 44 scattered getenv calls in 0.3.0).

Every read-once switch is parsed lazily on first access through env_flag()
(matching 0.3.0's rule: unset/empty/'0...' -> off, anything else -> on) so
CUDA-graph capture and replays never disagree.
"""
from __future__ import annotations

import dataclasses
import os
import sys
from typing import Optional

from .._env import env_flag


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_opt_str(name: str) -> Optional[str]:
    raw = os.environ.get(name)
    return raw if raw else None


_SENTINEL = object()
_PDL_CACHE_RAW: object = _SENTINEL
_PDL_CACHE_VAL: bool = True
_FC2_SWAP_CACHE_RAW: object = _SENTINEL
_FC2_SWAP_CACHE_VAL: bool = False


def pdl_enabled() -> bool:
    """Fast env-cached FSO_DISABLE_PDL check (dynamically reflects runtime os.environ updates)."""
    global _PDL_CACHE_RAW, _PDL_CACHE_VAL
    raw = os.environ.get("FSO_DISABLE_PDL")
    if raw == _PDL_CACHE_RAW:
        return _PDL_CACHE_VAL
    val = not env_flag("FSO_DISABLE_PDL", default=False)
    _PDL_CACHE_RAW = raw
    _PDL_CACHE_VAL = val
    return val


def fc2_swap_enabled() -> bool:
    """Fast env-cached FSO_FC2_SWAP check (matches 0.3.0: non-empty & first char != '0')."""
    global _FC2_SWAP_CACHE_RAW, _FC2_SWAP_CACHE_VAL
    raw = os.environ.get("FSO_FC2_SWAP")
    if raw == _FC2_SWAP_CACHE_RAW:
        return _FC2_SWAP_CACHE_VAL
    val = bool(raw) and raw[:1] != "0"
    _FC2_SWAP_CACHE_RAW = raw
    _FC2_SWAP_CACHE_VAL = val
    return val


@dataclasses.dataclass(frozen=True)
class RuntimeConfig:
    # Semantic switches (read once)
    batch_invariant: bool
    fc1_fused: bool
    moe_block_overlap: bool

    # A/B compat switches (read once)
    moe_compact: bool
    moe_slot_fused: bool
    grouped_slot: Optional[str]
    disable_streamk: bool
    smallm_route: str          # "rules" | "off" | "on"
    routing_compact_path: Optional[str]
    moe_routing_multi: Optional[str]

    # Debug / diagnostic overrides (read once)
    force_tile: Optional[str]
    force_ksplit: Optional[str]
    force_min_blocks: Optional[str]
    force_smallm: Optional[str]
    force_sched_group: Optional[str]
    moe_decode_gate: int
    moe_group_order: int
    moe_group_block: int
    gather_quant_once: int     # -1 auto, 0 pair-space, 1 token-scatter

    # sm_90 (H200) dense routing switches (read once, matching 0.3.0 dispatch.cuh)
    sm90_dense_splitk_raw: Optional[str]
    sm90_splitk_s: int         # 0 auto, 1..4 override
    sm90_swap_max_m: int       # 0 auto, >0 override
    sm90_swap_bn: int          # 0 auto, multiple of 8 in [16, 128]

    @property
    def pdl_enabled(self) -> bool:
        return pdl_enabled()

    @property
    def has_cascade_force(self) -> bool:
        return any(
            x is not None
            for x in (
                self.force_tile,
                self.force_ksplit,
                self.force_smallm,
                self.force_min_blocks,
                self.force_sched_group,
            )
        )


_CFG: Optional[RuntimeConfig] = None


def get_config() -> RuntimeConfig:
    global _CFG
    if _CFG is None:
        raw_sm = (os.environ.get("FSO_SMALLM_ROUTE") or "").strip().lower()
        if raw_sm in ("0", "off"):
            smallm_mode = "off"
        elif raw_sm in ("1", "on"):
            smallm_mode = "on"
        else:
            smallm_mode = "rules"

        raw_gqo = os.environ.get("FSO_GATHER_QUANT_ONCE")
        if raw_gqo is None or raw_gqo == "":
            gqo = -1
        elif raw_gqo[0] == "0":
            gqo = 0
        elif raw_gqo[0] == "1":
            gqo = 1
        else:
            gqo = -1

        _CFG = RuntimeConfig(
            batch_invariant=env_flag("FSO_BATCH_INVARIANT", default=False),
            fc1_fused=env_flag("FSO_FC1_FUSED", default=True),
            moe_block_overlap=env_flag("FSO_MOE_BLOCK_OVERLAP", default=True),
            moe_compact=env_flag("FSO_MOE_COMPACT", default=True),
            moe_slot_fused=env_flag("FSO_MOE_SLOT_FUSED", default=True),
            grouped_slot=_env_opt_str("FSO_GROUPED_SLOT"),
            disable_streamk=env_flag("FSO_DISABLE_STREAMK", default=False),
            smallm_route=smallm_mode,
            routing_compact_path=_env_opt_str("FSO_ROUTING_COMPACT_PATH"),
            moe_routing_multi=_env_opt_str("FSO_MOE_ROUTING_MULTI"),
            force_tile=_env_opt_str("FSO_FORCE_TILE"),
            force_ksplit=_env_opt_str("FSO_FORCE_KSPLIT"),
            force_min_blocks=_env_opt_str("FSO_FORCE_MIN_BLOCKS"),
            force_smallm=_env_opt_str("FSO_FORCE_SMALLM"),
            force_sched_group=_env_opt_str("FSO_FORCE_SCHED_GROUP"),
            moe_decode_gate=_env_int("FSO_MOE_DECODE_GATE", -1),
            moe_group_order=_env_int("FSO_MOE_GROUP_ORDER", -1),
            moe_group_block=_env_int("FSO_MOE_GROUP_BLOCK", -1),
            gather_quant_once=gqo,
            sm90_dense_splitk_raw=_env_opt_str("FSO_SM90_DENSE_SPLITK"),
            sm90_splitk_s=_env_int("FSO_SM90_SPLITK_S", 0),
            sm90_swap_max_m=_env_int("FSO_SM90_SWAP_MAX_M", 0),
            sm90_swap_bn=_env_int("FSO_SM90_SWAP_BN", 0),
        )
    return _CFG


def log_enabled() -> bool:
    """FSO_LOG is read per call (matches 0.3.0 env_vars contract)."""
    return env_flag("FSO_LOG", default=False)


def moe_scatter_warp_enabled() -> bool:
    """FSO_MOE_SCATTER_WARP is read per call (matches 0.3.0 env_vars contract)."""
    return env_flag("FSO_MOE_SCATTER_WARP", default=True)


def swap_bn_override() -> Optional[int]:
    """FSO_SWAP_BN override (centralized from gemm/fp8.py)."""
    raw = os.environ.get("FSO_SWAP_BN")
    if raw is None or not raw.strip():
        return None
    val = int(raw.strip())
    if val not in (0, 16, 32, 64):
        raise ValueError(f"FSO_SWAP_BN must be 0, 16, 32, or 64; got {raw!r}")
    return val


def log_stderr(msg: str) -> None:
    if log_enabled():
        print(f"[fso] {msg}", file=sys.stderr, flush=True)
