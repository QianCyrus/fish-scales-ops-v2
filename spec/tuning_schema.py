"""Tuning parameter schema and validator for tuned/<arch>.json.

Every threshold used by kernel-internal hybrid routing comes from tuned/<arch>.json
and is passed as unpacked int32 runtime scalars (RouteParams) at launch time,
never hard-coded inside AOT cubins.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

TUNING_SCHEMA_VERSION = 1

REQUIRED_PROVENANCE_KEYS = (
    "git_commit",
    "arch",
    "device",
    "measured_at",
    "bench_cmd",
)

# Canonical ordered int32 fields unpacked into AOT kernel launches when parameterized routing is used.
DENSE_ROUTE_FIELDS: tuple[str, ...] = (
    "splitk_min_k_blocks",
    "splitk_max_s",
    "splitk_tile_ratio_num",
    "splitk_tile_ratio_den",
    "raster_swizzle_log2",
    "batch_invariant",
    "force_route",
    "pdl_enabled",
)

QUANT_ROUTE_FIELDS: tuple[str, ...] = (
    "scatter_min_waves",
    "flat_max_waves",
    "stride_waves",
    "pdl_enabled",
    "force_route",
)

MOE_ROUTE_FIELDS: tuple[str, ...] = (
    "decode_m_gate",
    "group_order",
    "group_block",
    "batch_invariant",
    "force_route",
    "pdl_enabled",
)

ATTN_ROUTE_FIELDS: tuple[str, ...] = (
    "decode_split_target_waves",
    "prefill_tile_order",
    "batch_invariant",
    "force_route",
    "pdl_enabled",
)

HOST_FAMILY_SELECT_KEYS: tuple[str, ...] = (
    "smallm_m_max",
    "fused_combine_slab_bytes",
)

HOST_FAMILY_SELECT_OPTIONAL_KEYS: tuple[str, ...] = (
    "se_slot_max_expected_m",
    "silu_1x32_decode_max_m",
)

# dense_bsfp8 adds the host-side route threshold of the sm_90 dense SwiGLU (S2): the fused dual-box gate/up kernel
# runs only when its tile count reaches swiglu_min_tiles_pct % of the SMs (fewer tiles cannot fill the HBM bandwidth).
# The key lives in every tuned file's dense_bsfp8 section; only the sm_90a value is read.
DENSE_BSFP8_ROUTE_FIELDS: tuple[str, ...] = DENSE_ROUTE_FIELDS + ("swiglu_min_tiles_pct",)

FAMILY_FIELDS: dict[str, tuple[str, ...]] = {
    "dense_mxfp8": DENSE_ROUTE_FIELDS,
    "dense_smallm": DENSE_ROUTE_FIELDS,
    "dense_bsfp8": DENSE_BSFP8_ROUTE_FIELDS,
    "quant": QUANT_ROUTE_FIELDS,
    "moe_grouped": MOE_ROUTE_FIELDS,
    "attention": ATTN_ROUTE_FIELDS,
}

# Inclusive numeric bounds (min_val, max_val_or_None) for every family route parameter.
FIELD_BOUNDS: dict[str, tuple[int, int | None]] = {
    "splitk_min_k_blocks": (1, None),
    "splitk_max_s": (1, 64),
    "splitk_tile_ratio_num": (1, None),
    "splitk_tile_ratio_den": (1, None),
    "raster_swizzle_log2": (0, 8),
    "scatter_min_waves": (1, None),
    "flat_max_waves": (1, None),
    "stride_waves": (1, None),
    "decode_m_gate": (0, None),
    "group_order": (0, None),
    "group_block": (1, None),
    "decode_split_target_waves": (1, None),
    "prefill_tile_order": (0, None),
    "batch_invariant": (0, 1),
    "pdl_enabled": (0, 1),
    "force_route": (-1, None),
    "swiglu_min_tiles_pct": (0, 100),
}


def validate_tuning(
    data: dict[str, Any],
    kernels_meta: dict[str, Any] | None = None,
    *,
    expected_archs: tuple[str, ...] | None = None,
) -> list[str]:
    """Validate tuned/<arch>.json structure, provenance, types, bounds, and alignment with kernels_meta.json."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["tuning root must be a JSON object"]
    if data.get("schema_version") != TUNING_SCHEMA_VERSION:
        errors.append(f"schema_version must be {TUNING_SCHEMA_VERSION}, got {data.get('schema_version')!r}")

    prov = data.get("provenance")
    if not isinstance(prov, dict):
        errors.append("missing or non-object 'provenance'")
    else:
        for key in REQUIRED_PROVENANCE_KEYS:
            val = prov.get(key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"provenance.{key} must be a non-empty string")
        if expected_archs is not None:
            arch_val = prov.get("arch")
            if arch_val not in expected_archs:
                errors.append(f"provenance.arch must be in {expected_archs}, got {arch_val!r}")

    host_select = data.get("host_family_select")
    if not isinstance(host_select, dict):
        errors.append("missing or non-object 'host_family_select'")
    else:
        sm_m_max = host_select.get("smallm_m_max")
        if not isinstance(sm_m_max, int) or isinstance(sm_m_max, bool) or not (0 <= sm_m_max <= 128):
            errors.append(f"host_family_select.smallm_m_max must be int in [0, 128], got {sm_m_max!r}")
        slab = host_select.get("fused_combine_slab_bytes")
        if not isinstance(slab, int) or isinstance(slab, bool) or slab <= 0:
            errors.append(f"host_family_select.fused_combine_slab_bytes must be positive int, got {slab!r}")
        if "se_slot_max_expected_m" in host_select:
            se_exp = host_select["se_slot_max_expected_m"]
            if not isinstance(se_exp, int) or isinstance(se_exp, bool) or se_exp < 0:
                errors.append(
                    f"host_family_select.se_slot_max_expected_m must be non-negative int, got {se_exp!r}"
                )
        if "silu_1x32_decode_max_m" in host_select:
            rows = host_select["silu_1x32_decode_max_m"]
            if not isinstance(rows, int) or isinstance(rows, bool) or not 0 <= rows <= 32:
                errors.append(f"host_family_select.silu_1x32_decode_max_m must be int in [0, 32], got {rows!r}")
        extra_hs = set(host_select) - set(HOST_FAMILY_SELECT_KEYS) - set(HOST_FAMILY_SELECT_OPTIONAL_KEYS)
        if extra_hs:
            errors.append(f"host_family_select has unknown keys: {sorted(extra_hs)}")

    families = data.get("families")
    if not isinstance(families, dict):
        errors.append("missing or non-object 'families'")
    else:
        for fam, fields in FAMILY_FIELDS.items():
            cfg = families.get(fam)
            if not isinstance(cfg, dict):
                errors.append(f"families.{fam} missing or non-object")
                continue
            for field in fields:
                v = cfg.get(field)
                if not isinstance(v, int) or isinstance(v, bool):
                    errors.append(f"families.{fam}.{field} must be int, got {v!r}")
                elif field in FIELD_BOUNDS:
                    lo, hi = FIELD_BOUNDS[field]
                    if v < lo or (hi is not None and v > hi):
                        bound_desc = f">= {lo}" if hi is None else f"in [{lo}, {hi}]"
                        errors.append(f"families.{fam}.{field} must be {bound_desc}, got {v!r}")
            extra = set(cfg) - set(fields)
            if extra:
                errors.append(f"families.{fam} has unknown keys: {sorted(extra)}")
        extra_fams = set(families) - set(FAMILY_FIELDS)
        if extra_fams:
            errors.append(f"families has unknown family keys: {sorted(extra_fams)}")

    if kernels_meta is not None:
        meta_kernels = kernels_meta.get("kernels", {})
        for kname, kinfo in meta_kernels.items():
            fam = kinfo.get("tuning_family")
            if fam is not None and (not isinstance(families, dict) or fam not in families):
                errors.append(f"kernel {kname!r} references unknown tuning_family {fam!r}")
            req_fields = kinfo.get("route_fields", [])
            if fam and isinstance(families, dict) and fam in families:
                missing = [f for f in req_fields if f not in families[fam]]
                if missing:
                    errors.append(f"kernel {kname!r} requires route fields {missing} missing from families.{fam}")

    return errors


def load_tuning(path: pathlib.Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    errs = validate_tuning(data)
    if errs:
        raise ValueError(f"Invalid tuning file {path}: " + "; ".join(errs))
    return data
