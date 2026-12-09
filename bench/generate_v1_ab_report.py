#!/usr/bin/env python3
"""Pointwise-First A/B Markdown Report Generator: FSO 0.3.0 vs FSO V2.

Reads ``<results_root>/{h200,b300,5090}/`` (``ab_manifest.json``, ``parity.json``,
``030/*.jsonl``, ``v2/*.jsonl``, ``030/cupti_*.json``, ``v2/cupti_*.json``, and
optional ``abba_*.json``) and emits a structured pointwise-first Markdown report
enforcing ``docs/perf/V2_POINTWISE_CONTRACT.md``:

  - Every evaluated cell reports ``0.3.0 µs``, ``V2 µs``, ``Speedup``,
    ``Theoretical Floor µs``, ``Acceptance Roofline %`` (strictly
    ``mbu_copy_floor_pct`` / ``mfu_boost_pct`` / ``ref_best_pct`` /
    ``launch_budget_pct`` — NEVER ``mfu_live_pct``), ``Cold/Hot L2``,
    diagnostic ``Live SM MHz / Live MFU %``, and strict ``PASS / TIE / FAIL``.
  - Dedicated **Pointwise Regression Audit** section explicitly enumerates ALL
    ``< 1.00×``, ``FAIL``, and physically invalid (``l2_hot`` / ``>100%`` copy floor)
    cells per card (never hiding behind Geomean).
  - Row 7 (Composite Chains) uses the dedicated ``composite_chains`` parity family
    from ``verify_parity_030_vs_v2.py``.
  - Complete **Provenance & Reproducibility Audit** section displaying commits,
    source-tree SHA256, compiled ``.so`` SHA256s, ``build_info``, paths, GPU lock
    wrappers, and exact command lines for both 0.3.0 and V2 on every card.

Standard library + pure-Python ``_bench_common`` only (zero torch/CUDA dependency).

Usage:
    python3 bench/generate_v1_ab_report.py \\
        --results-root /tmp/fso_v1_ab \\
        --out /tmp/fso_v1_ab/REPORT_030_VS_V2.md
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import math
import os
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _bench_common import (  # noqa: E402
    evaluate_pointwise_verdict,
    evaluate_roofline,
    get_static_gpu_spec,
)


CARDS = [
    ("h200", "H200 (sm_90)", 90),
    ("b300", "B300 (sm_103)", 100),
    ("5090", "RTX 5090 (sm_120)", 120),
]


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _geomean(ratios: list[float]) -> float | None:
    vals = [r for r in ratios if isinstance(r, (int, float)) and math.isfinite(r) and r > 0.0]
    if not vals:
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _spd(t030: float | None, tv2: float | None) -> float | None:
    if (
        isinstance(t030, (int, float))
        and isinstance(tv2, (int, float))
        and math.isfinite(t030)
        and math.isfinite(tv2)
        and t030 > 0.0
        and tv2 > 0.0
    ):
        return float(t030) / float(tv2)
    return None


def _fmt_f(v: float | None, nd: int = 2) -> str:
    if not isinstance(v, (int, float)) or not math.isfinite(v):
        return "—"
    return f"{v:.{nd}f}"


def _fmt_spd(v: float | None) -> str:
    if not isinstance(v, (int, float)) or not math.isfinite(v):
        return "—"
    return f"**{v:.2f}×**"


def _fmt_pct(v: float | None) -> str:
    if not isinstance(v, (int, float)) or not math.isfinite(v):
        return "—"
    return f"{v:.1f}%"


def _clamp_cos(v: float | None) -> float | None:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return min(float(v), 1.0)
    return None


def _load_jsonl(path: str) -> tuple[dict, list[dict]]:
    if not os.path.isfile(path):
        return {}, []
    header: dict = {}
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if obj.get("_device") is not None or obj.get("_header") or obj.get("kind") == "meta":
                if not header:
                    header = obj
            elif obj.get("_abort"):
                continue
            else:
                rows.append(obj)
    return header, rows


def _load_json(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _find_cupti_json(arm_dir: str, card: str) -> dict | None:
    p = os.path.join(arm_dir, f"cupti_breakdown_{card}.json")
    data = _load_json(p)
    if data is not None:
        return data
    for m in sorted(glob.glob(os.path.join(arm_dir, "cupti_*.json"))):
        data = _load_json(m)
        if data is not None:
            return data
    return None


def _find_abba_jsons(cdir: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(cdir, "abba_*.json"))):
        d = _load_json(p)
        if isinstance(d, dict) and "points" in d:
            out.append(d)
    return out


def _card_dirs(root: str, card: str) -> tuple[str, str, str]:
    cdir = os.path.join(root, card)
    return cdir, os.path.join(cdir, "030"), os.path.join(cdir, "v2")


# ---------------------------------------------------------------------------
# Calibration & Cell Evaluation (pointwise roofline + verdict, NEVER mfu_live_pct!)
# ---------------------------------------------------------------------------
def _extract_card_calibration(cd: dict) -> dict[str, Any]:
    spec = get_static_gpu_spec(cd["card"])
    copy_floor_gbps: float | None = None
    empty_graph_floor_us: float | None = None
    l2_bytes: int = int(spec["l2_bytes"])
    peak_dram_gbps: float = float(spec["peak_dram_gbps"])
    peak_fp8_tflops: float = float(spec["peak_fp8_tflops"])
    peak_bf16_tflops: float = float(spec["peak_bf16_tflops"])
    boost_clk_mhz: float = float(spec["boost_clk_mhz"])

    # Prefer same-session calibration from Stage 0 JSONL headers / ABBA metadata
    candidates_hdr: list[dict] = []
    for arm in ("v2", "030"):
        q_hdr, _ = cd["quant"].get(arm, ({}, []))
        if q_hdr:
            candidates_hdr.append(q_hdr)
        if cd["card"] == "5090":
            for akey in ("decode_table", "causal_decode", "extend"):
                ah, _ = cd["attn"].get(arm, {}).get(akey, ({}, []))
                if ah:
                    candidates_hdr.append(ah)
    for abba in cd.get("abba", []):
        m = abba.get("meta")
        if isinstance(m, dict):
            candidates_hdr.append({
                "_copy_floor_gbps": m.get("copy_floor_gbps"),
                "_launch_floor": m.get("launch_floor"),
                "_l2_bytes": m.get("l2_bytes"),
                "_peak_dram_gbps": m.get("peak_dram_gbps"),
                "_peak_fp8_tflops": m.get("peak_fp8_tflops"),
            })

    for h in candidates_hdr:
        if copy_floor_gbps is None and isinstance(h.get("_copy_floor_gbps"), (int, float)) and h["_copy_floor_gbps"] > 0:
            copy_floor_gbps = float(h["_copy_floor_gbps"])
        lf = h.get("_launch_floor")
        if empty_graph_floor_us is None and isinstance(lf, dict):
            val = lf.get("multi_call_per_node_us")
            if isinstance(val, (int, float)) and val > 0:
                empty_graph_floor_us = float(val)
        if isinstance(h.get("_l2_bytes"), (int, float)) and h["_l2_bytes"] > 0:
            l2_bytes = int(h["_l2_bytes"])
        if isinstance(h.get("_peak_dram_gbps"), (int, float)) and h["_peak_dram_gbps"] > 0:
            peak_dram_gbps = float(h["_peak_dram_gbps"])
        if isinstance(h.get("_peak_fp8_tflops"), (int, float)) and h["_peak_fp8_tflops"] > 0:
            peak_fp8_tflops = float(h["_peak_fp8_tflops"])

    return {
        "copy_floor_gbps": copy_floor_gbps,
        "empty_graph_floor_us": empty_graph_floor_us,
        "l2_bytes": l2_bytes,
        "peak_dram_gbps": peak_dram_gbps,
        "peak_fp8_tflops": peak_fp8_tflops,
        "peak_bf16_tflops": peak_bf16_tflops,
        "boost_clk_mhz": boost_clk_mhz,
    }


def _eval_cell(
    cd: dict,
    *,
    operator: str,
    cell_label: str,
    t030: float | None,
    tv2: float | None,
    flops: float = 0.0,
    io_bytes: float = 0.0,
    cold_bytes: int | None = None,
    row_v2: dict | None = None,
    use_bf16_peak: bool = False,
    regime_override: str | None = None,
    ref_best_us: float | None = None,
    record_audit: bool = True,
) -> dict[str, Any]:
    """Evaluate a single pointwise cell against contract roofline + verdict rules."""
    cal = cd["cal"]
    rv2 = row_v2 or {}
    l2_b = int(rv2.get("l2_bytes") or cal["l2_bytes"])
    cf_gbps = rv2.get("copy_floor_gbps") if isinstance(rv2.get("copy_floor_gbps"), (int, float)) else cal["copy_floor_gbps"]
    ef_us = rv2.get("launch_floor_multi_us") if isinstance(rv2.get("launch_floor_multi_us"), (int, float)) else cal["empty_graph_floor_us"]
    live_sm = rv2.get("live_sm_mhz") if isinstance(rv2.get("live_sm_mhz"), (int, float)) else None

    if cold_bytes is None:
        if isinstance(rv2.get("cold_bytes"), (int, float)) and rv2["cold_bytes"] > 0:
            cold_bytes = int(rv2["cold_bytes"])
        elif rv2.get("l2_hot") is True:
            cold_bytes = 0
        elif rv2.get("l2_hot") is False:
            cold_bytes = 3 * l2_b
        else:
            # Legacy V1 JSONLs (dense/mlp/issue12/moe) enforce R * active_bytes >= 2 * L2 via weight_copies()
            wc = rv2.get("weight_copies") or rv2.get("copies") or rv2.get("rotations")
            if isinstance(wc, (int, float)) and wc > 0 and io_bytes > 0:
                cold_bytes = int(wc * io_bytes)
            else:
                cold_bytes = 2 * l2_b  # legacy cold-L2 default when field absent

    peak_tf = cal["peak_bf16_tflops"] if use_bf16_peak else cal["peak_fp8_tflops"]
    roof = evaluate_roofline(
        tv2,
        flops=flops,
        io_bytes=io_bytes,
        peak_tflops=peak_tf if flops > 0 else None,
        boost_clk_mhz=cal["boost_clk_mhz"],
        live_sm_mhz=live_sm,
        copy_floor_gbps=cf_gbps,
        peak_dram_gbps=cal["peak_dram_gbps"],
        empty_graph_floor_us=ef_us,
        cold_bytes=cold_bytes,
        l2_bytes=l2_b,
        ref_best_us=ref_best_us,
        regime_override=regime_override,
    )

    # Respect explicit l2_hot / sanity_alarm recorded by the benchmark worker itself
    if rv2.get("l2_hot") is True:
        roof["l2_hot"] = True
        if roof["regime"] == "memory":
            roof["mbu_copy_floor_pct"] = None
            roof["acceptance_roofline_pct"] = None
            roof["roofline_pass"] = False
            roof["physical_sanity_ok"] = False
    if rv2.get("sanity_alarm") is True:
        roof["sanity_alarm"] = True
        roof["physical_sanity_ok"] = False
        roof["acceptance_roofline_pct"] = None
        roof["roofline_pass"] = False
        roof["sanity_reason"] = rv2.get("sanity_reason") or roof.get("sanity_reason")

    verd = evaluate_pointwise_verdict(
        t030,
        tv2,
        t030_ci95=None,  # Single-pass suite has no multi-round ABBA CI -> strict V2 <= 0.3.0
        tv2_ci95=None,
        acceptance_roofline_pct=roof["acceptance_roofline_pct"],
        regime=roof["regime"],
        l2_hot=roof["l2_hot"],
        physical_sanity_ok=roof["physical_sanity_ok"],
        sanity_alarm=roof["sanity_alarm"],
    )

    res = {
        "card": cd["card"],
        "operator": operator,
        "cell": cell_label,
        "t030_us": t030,
        "tv2_us": tv2,
        **roof,
        **verd,
    }
    if record_audit and t030 is not None and tv2 is not None:
        cd["audit"].append(res)
    return res


def _fmt_l2(ev: dict) -> str:
    if ev.get("sanity_alarm"):
        return "**ALARM (>100%)**"
    if ev.get("l2_hot"):
        return "HOT"
    return "COLD"


def _fmt_diag_sm(ev: dict) -> str:
    sm = ev.get("live_sm_mhz")
    lm = ev.get("mfu_live_pct")
    if sm is None and lm is None:
        return "—"
    sm_s = f"{sm:.0f} MHz" if isinstance(sm, (int, float)) else "—"
    lm_s = f"{lm:.1f}%" if isinstance(lm, (int, float)) else "—"
    return f"{sm_s} / {lm_s}"


def _fmt_roof(ev: dict) -> str:
    if ev.get("sanity_alarm"):
        return "**INVALID**"
    rp = ev.get("acceptance_roofline_pct")
    if rp is None:
        return "N/A (HOT)" if ev.get("l2_hot") else "—"
    tag = {
        "mbu_copy_floor_pct": "MBU",
        "mbu_spec_pct_fallback": "MBU*",
        "mfu_boost_pct": "MFU_b",
        "ref_best_pct": "Ref",
        "launch_budget_pct": "Lch",
    }.get(ev.get("acceptance_roofline_metric", ""), "")
    return f"{rp:.1f}% ({tag})" if tag else f"{rp:.1f}%"


def _fmt_verdict(ev: dict) -> str:
    v = ev.get("verdict", "—")
    if v == "FAIL":
        return "**FAIL**"
    if v == "TIE":
        return "TIE"
    if v == "PASS":
        return "PASS"
    return v


# ---------------------------------------------------------------------------
# Issue #12 composite calculators (exact match to bench_issue12_dense.py)
# ---------------------------------------------------------------------------
def _arm_us(row: dict | None, arm: str) -> float | None:
    if not row or "error" in row:
        return None
    a = row.get("arms", {}).get(arm)
    if isinstance(a, dict) and isinstance(a.get("us"), (int, float)):
        return float(a["us"])
    return None


def _compute_tower_composites(rows_by_role_m: dict[tuple[str, int], dict], M: int) -> dict[str, float | None]:
    def u(role: str, arm: str) -> float | None:
        return _arm_us(rows_by_role_m.get((role, M)), arm)

    def ssum(terms: list[tuple[float, float | None]]) -> float | None:
        tot = 0.0
        for mult, val in terms:
            if val is None:
                return None
            tot += mult * val
        return tot

    mult_roles = [("q", 96), ("out_proj", 32), ("fc1", 32), ("fc2", 32), ("conv_out", 1), ("proj1", 1), ("proj2", 1)]
    out: dict[str, float | None] = {}
    for arm in ("bf16", "fso_today", "fso_epi"):
        out[arm] = ssum([(m, u(r, arm)) for r, m in mult_roles])

    out["fso_best_fsoquant"] = ssum([
        (32, u("q", "fso_quant")),
        (96, u("q", "fso_epi_2b")),
        (32, u("out_proj", "fso_epi")),
        (32, u("fc1", "fso_quant")),
        (32, u("fc1", "fso_q_2b")),
        (32, u("fc2", "fso_epi_2b")),
        (1, u("conv_out", "fso_epi")),
        (1, u("proj1", "fso_quant")),
        (1, u("proj1", "fso_q_2b")),
        (1, u("proj2", "fso_epi_2b")),
    ])
    out["fso_best_producerquant"] = ssum([
        (96, u("q", "fso_epi_2b")),
        (32, u("out_proj", "fso_epi")),
        (32, u("fc1", "fso_q_2b")),
        (32, u("fc2", "fso_epi_2b")),
        (1, u("conv_out", "fso_epi")),
        (1, u("proj1", "fso_q_2b")),
        (1, u("proj2", "fso_epi_2b")),
    ])
    return out


def _compute_llm_composites(
    rows_by_role_m: dict[tuple[str, int], dict], M: int, qkv_role: str, o_role: str
) -> dict[str, float | None]:
    def u(role: str, arm: str) -> float | None:
        return _arm_us(rows_by_role_m.get((role, M)), arm)

    def ssum(vals: list[float | None]) -> float | None:
        if any(v is None for v in vals):
            return None
        return 48.0 * sum(vals)  # type: ignore[arg-type]

    return {
        "bf16": ssum([u(qkv_role, "bf16"), u(o_role, "bf16")]),
        "fso_today": ssum([u(qkv_role, "fso_today"), u(o_role, "fso_today")]),
        "fso_best_fsoquant": ssum([u(qkv_role, "fso_quant"), u(qkv_role, "fso_epi_2b"), u(o_role, "fso_epi")]),
        "fso_best_producerquant": ssum([u(qkv_role, "fso_epi_2b"), u(o_role, "fso_epi")]),
    }


def _index_issue12_roles(rows: list[dict]) -> dict[tuple[str, int], dict]:
    idx: dict[tuple[str, int], dict] = {}
    for r in rows:
        if r.get("group") == "issue12_dense_roles" and "error" not in r and "role" in r and "M" in r:
            idx[(str(r["role"]), int(r["M"]))] = r
    return idx


# ---------------------------------------------------------------------------
# Data loading per card
# ---------------------------------------------------------------------------
def _load_card_data(root: str, card: str, sm: int) -> dict[str, Any]:
    cdir, d030, dv2 = _card_dirs(root, card)
    data: dict[str, Any] = {
        "card": card,
        "sm": sm,
        "exists": os.path.isdir(cdir),
        "manifest": _load_json(os.path.join(cdir, "ab_manifest.json")),
        "parity": _load_json(os.path.join(cdir, "parity.json")),
        "abba": _find_abba_jsons(cdir) if os.path.isdir(cdir) else [],
        "dense": {},
        "mlp": {},
        "issue12": {},
        "moe": {},
        "quant": {},
        "attn": {},
        "cupti": {},
        "audit": [],
    }
    if not data["exists"]:
        data["cal"] = _extract_card_calibration(data)
        return data

    for arm, adir in (("030", d030), ("v2", dv2)):
        data["dense"][arm] = {
            "qwen3-4b": _load_jsonl(os.path.join(adir, f"gemm_sm{sm}_qwen3_4b.jsonl")),
            "qwen3-30a3": _load_jsonl(os.path.join(adir, f"gemm_sm{sm}_qwen3_30a3_dense.jsonl")),
            "qwen3.5-35a3": _load_jsonl(os.path.join(adir, f"gemm_sm{sm}_qwen3_35a3_dense.jsonl")),
        }
        data["mlp"][arm] = _load_jsonl(os.path.join(adir, f"gemm_sm{sm}_qwen3_4b_mlp_fwd.jsonl"))
        data["issue12"][arm] = _load_jsonl(os.path.join(adir, f"issue12_roles_{card}.jsonl"))
        data["moe"][arm] = {
            "30a3_uniform": _load_jsonl(os.path.join(adir, f"perf_moe_qwen3_30a3_{card}.jsonl")),
            "35a3_uniform": _load_jsonl(os.path.join(adir, f"perf_moe_qwen3_35a3_{card}.jsonl")),
            "35a3_shared": _load_jsonl(os.path.join(adir, f"perf_moe_qwen3_35a3_shared_{card}.jsonl")),
            "30a3_skew": _load_jsonl(os.path.join(adir, f"perf_moe_qwen3_30a3_skew_{card}.jsonl")),
            "35a3_skew": _load_jsonl(os.path.join(adir, f"perf_moe_qwen3_35a3_skew_{card}.jsonl")),
            "30a3_padded": _load_jsonl(os.path.join(adir, f"perf_moe_qwen3_30a3_padded_{card}.jsonl")),
            "35a3_padded": _load_jsonl(os.path.join(adir, f"perf_moe_qwen3_35a3_padded_{card}.jsonl")),
            "30a3_ep2": _load_jsonl(os.path.join(adir, f"perf_moe_qwen3_30a3_ep2_{card}.jsonl")),
            "35a3_ep2": _load_jsonl(os.path.join(adir, f"perf_moe_qwen3_35a3_ep2_{card}.jsonl")),
        }
        data["quant"][arm] = _load_jsonl(os.path.join(adir, f"quant_{card}.jsonl"))
        if card == "5090":
            data["attn"][arm] = {
                "causal_decode": _load_jsonl(os.path.join(adir, "attn_qwen3_llama3_causal_decode_5090.jsonl")),
                "noncausal": _load_jsonl(os.path.join(adir, "attn_qwen3_llama3_noncausal_5090.jsonl")),
                "extend": _load_jsonl(os.path.join(adir, "attn_extend_paged_5090.jsonl")),
                "decode_table": _load_jsonl(os.path.join(adir, "attn_decode_table_5090.jsonl")),
            }
        data["cupti"][arm] = _find_cupti_json(adir, card)

    data["cal"] = _extract_card_calibration(data)
    return data


# ---------------------------------------------------------------------------
# Summary statistics & parity helpers
# ---------------------------------------------------------------------------
def _parity_summary(
    cd: dict,
    families: tuple[str, ...] | None = None,
    op_names: tuple[str, ...] | None = None,
) -> str:
    p = cd.get("parity")
    if not p:
        return "—"
    res = p.get("results", [])
    if families is not None:
        res = [r for r in res if r.get("op_family") in families]
    if op_names is not None:
        res = [r for r in res if r.get("op_name") in op_names]
    if not res:
        return "—"
    passed = sum(1 for r in res if r.get("pass"))
    tot = len(res)
    return f"PASS ({passed}/{tot})" if passed == tot else f"**FAIL ({passed}/{tot})**"


def _pointwise_bucket_summary(records: list[dict]) -> tuple[str, str]:
    """Return (pointwise PASS/FAIL + worst speedup string, secondary geomean string)."""
    valid = [r for r in records if isinstance(r.get("speedup"), (int, float))]
    if not valid:
        return "—", "—"
    n_pass = sum(1 for r in valid if r.get("verdict") == "PASS")
    n_tie = sum(1 for r in valid if r.get("verdict") == "TIE")
    n_fail = sum(1 for r in valid if r.get("verdict") == "FAIL")
    worst = min(r["speedup"] for r in valid)
    gm = _geomean([r["speedup"] for r in valid])
    if n_fail == 0:
        pw = f"PASS {n_pass}/{len(valid)}" + (f" ({n_tie}T)" if n_tie else "") + f" min {worst:.2f}×"
    else:
        pw = f"**FAIL {n_fail}/{len(valid)}** (min {worst:.2f}×)"
    return pw, _fmt_spd(gm)


def _count_card_errors(cd: dict) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not cd["exists"]:
        return out
    for arm in ("030", "v2"):
        ok_n, err_n, na_n, invalid_n = 0, 0, 0, 0
        samples: list[str] = []

        def inspect_row(step: str, r: dict):
            nonlocal ok_n, err_n, na_n, invalid_n
            if "na" in r:
                na_n += 1
                return
            if "error" in r:
                msg = str(r["error"])
                if msg.startswith("n/a"):
                    na_n += 1
                else:
                    err_n += 1
                    if len(samples) < 8:
                        samples.append(f"{step}: {msg[:100]}")
                return
            if r.get("sanity_alarm") is True:
                invalid_n += 1
            nested_err = False
            for k in ("bf16", "bsfp8", "mxfp8", "smm_mxfp8"):
                v = r.get(k)
                if isinstance(v, dict) and "error" in v:
                    msg = str(v["error"])
                    if msg.startswith("n/a"):
                        na_n += 1
                    else:
                        err_n += 1
                        nested_err = True
                        if len(samples) < 8:
                            samples.append(f"{step}.{k}: {msg[:100]}")
            if not nested_err:
                ok_n += 1

        for fam, (_, rows) in cd["dense"][arm].items():
            for r in rows:
                inspect_row(f"dense/{fam}", r)
        for r in cd["mlp"][arm][1]:
            inspect_row("mlp_fwd", r)
        for r in cd["issue12"][arm][1]:
            inspect_row("issue12", r)
        for skey, (_, rows) in cd["moe"][arm].items():
            for r in rows:
                inspect_row(f"moe/{skey}", r)
        for r in cd["quant"][arm][1]:
            inspect_row("quant", r)
        if cd["card"] == "5090":
            for akey, (_, rows) in cd["attn"][arm].items():
                for r in rows:
                    inspect_row(f"attn/{akey}", r)
        cjson = cd["cupti"].get(arm)
        if cjson:
            for wk in ("audio_tower_32l", "qwen35_35a3_40l"):
                for r in cjson.get(wk, []):
                    inspect_row(f"cupti/{wk}", r)
        out[arm] = {"ok": ok_n, "errors": err_n, "na": na_n, "invalid": invalid_n, "samples": samples}
    return out


# ---------------------------------------------------------------------------
# CUPTI category re-aggregation helper
# ---------------------------------------------------------------------------
_CUPTI_FUSED_GEMM_EXCL = (
    "dense_mxfp8_quant", "dense_smallm", "prequant", "kernel_quant_out",
    "splitk_reduce_quant", "swapab_swiglu", "grouped_swiglu",
    "grouped_masked_swiglu", "2wg_swiglu", "sm120blockscaledkernel",
    "sm100moe", "fsosm100slotgemm",
)
_CUPTI_STANDALONE_QUANT_KEYS = (
    "quantize", "scale_1x128", "silu_chunk_mul_quant", "repack_fp8", "quant_",
)
_CUPTI_QWEN35_OTHER_KEYS = (
    "fillfunctor", "at::native::", "vectorized_elementwise", "elementwise_kernel", "cudafunctor",
)


def _reaggregate_cupti_categories(rec: dict, workload: str) -> dict[str, float]:
    saved = rec.get("categories_us") or {}
    tks = rec.get("top_kernels")
    csum = rec.get("cupti_sum_us")
    if not tks or not isinstance(csum, (int, float)) or csum <= 0.0:
        return dict(saved)
    tk_sum = sum(float(k.get("total_us_per_pass", 0.0)) for k in tks)
    if abs(tk_sum - float(csum)) / float(csum) > 0.01:
        return dict(saved)
    if workload == "audio_tower_32l":
        cats = {"GEMM": 0.0, "Quant": 0.0, "Epilogue_Torch": 0.0, "Other": 0.0}
    else:
        cats = {"Dense_GEMM": 0.0, "MoE_GEMM": 0.0, "MoE_Routing_Combine": 0.0, "Quant": 0.0, "Other": 0.0}
    for k in tks:
        nl = str(k.get("name", "")).lower()
        cat = str(k.get("category", "Other"))
        if any(q in nl for q in _CUPTI_STANDALONE_QUANT_KEYS) and not any(ex in nl for ex in _CUPTI_FUSED_GEMM_EXCL):
            cat = "Quant"
        elif workload == "audio_tower_32l" and "fillfunctor" in nl:
            cat = "Other"
        elif workload == "qwen35_35a3_40l" and any(w in nl for w in _CUPTI_QWEN35_OTHER_KEYS):
            cat = "Other"
        if cat not in cats:
            cat = "Other"
        cats[cat] += float(k.get("total_us_per_pass", 0.0))
    return cats


# ---------------------------------------------------------------------------
# Detailed Operator Sections (populate cd["audit"] while rendering)
# ---------------------------------------------------------------------------
def _bsfp8_weight_bytes(N: int, K: int) -> int:
    """Exact 128x128 BSFP8 weight bytes: FP8 payload + FP32 128x128 block scales."""
    return int(N * K + ((N + 127) // 128) * ((K + 127) // 128) * 4)


def _bsfp8_act_bytes(M: int, K: int, *, packed_ue8m0: bool) -> int:
    """Exact 1x128 BSFP8 activation bytes: FP8 payload + 1x128 scales (FP32 on sm90, 1B packed UE8M0 on sm100/sm120)."""
    scale_elem = 1 if packed_ue8m0 else 4
    return int(M * K + M * ((K + 127) // 128) * scale_elem)


def _render_section_dense_gemm(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## 1. Dense GEMM (Per-Projection BSFP8 & MXFP8 + Cubic MFU Sweep)", ""]
    for card, label, _ in active_cards:
        cd = all_data[card]
        L.append(f"### 1.{card.upper()} — {label}")
        L.append("")
        if not cd["exists"]:
            L.append("*(not run / missing)*\n")
            continue
        precs = ("bsfp8",) if card == "h200" else ("mxfp8", "bsfp8")
        any_rows = False
        for fam in ("qwen3-4b", "qwen3-30a3", "qwen3.5-35a3"):
            _, r0 = cd["dense"]["030"][fam]
            _, r2 = cd["dense"]["v2"][fam]
            if not r0 and not r2:
                continue
            any_rows = True
            m0 = {(x.get("tag"), x.get("M"), x.get("N"), x.get("K")): x for x in r0 if "M" in x}
            m2 = {(x.get("tag"), x.get("M"), x.get("N"), x.get("K")): x for x in r2 if "M" in x}
            tags = sorted({k[0] for k in (set(m0) | set(m2)) if k[0] is not None},
                          key=lambda t: (1 if t == "cubic" else 0, t))
            L.append(f"#### Family `{fam}`")
            L.append("")

            for prec in precs:
                op_bucket = f"1a. Dense GEMM — MXFP8" if prec == "mxfp8" else f"1b. Dense GEMM — BSFP8"
                evs_all: list[dict] = []
                # Evaluate ALL measured points (never dropping any cell from pointwise audit!)
                rows_by_tag: dict[str, list[tuple[tuple, dict, dict, dict]]] = {}
                for tag in tags:
                    keys = sorted([k for k in (set(m0) | set(m2)) if k[0] == tag], key=lambda k: k[1])
                    rows_by_tag[tag] = []
                    for k in keys:
                        x0, x2 = m0.get(k, {}), m2.get(k, {})
                        p0 = x0.get(prec) if isinstance(x0.get(prec), dict) else {}
                        p2 = x2.get(prec) if isinstance(x2.get(prec), dict) else {}
                        u0 = p0.get("us")
                        u2 = p2.get("us")
                        M, N, K = int(k[1]), int(k[2]), int(k[3])
                        flops = 2.0 * M * N * K
                        # FP8 weights + scales + FP8 activations + BF16 output
                        if prec == "bsfp8":
                            w_b = _bsfp8_weight_bytes(N, K)
                            a_b = _bsfp8_act_bytes(M, K, packed_ue8m0=(card != "h200"))
                        else:
                            w_b = int(N * K * (33 / 32))
                            a_b = int(M * K * (33 / 32))
                        io_b = int(w_b + a_b + M * N * 2)
                        wc = p2.get("weight_copies")
                        cb = int(wc * w_b) if isinstance(wc, (int, float)) else None
                        ev = _eval_cell(
                            cd,
                            operator=op_bucket,
                            cell_label=f"{fam}/{tag} ({prec}) {M}x{N}x{K}",
                            t030=u0, tv2=u2,
                            flops=flops, io_bytes=io_b, cold_bytes=cb, row_v2=p2,
                        )
                        evs_all.append(ev)
                        rows_by_tag[tag].append((k, x0, x2, ev))

                pw_s, gm_s = _pointwise_bucket_summary(evs_all)
                L.append(f"**Precision `{prec}`** — Pointwise: {pw_s} | Geomean (diag): {gm_s}\n")
                L.append(f"<details><summary>All `{fam}` (`{prec}`) pointwise cells ({len(evs_all)} cells)</summary>\n")
                L.append("| Tag | M | N | K | 0.3.0 µs | V2 µs | Speedup | Floor µs | Accept Roof% | L2 | Diag SM / Live MFU | Verdict |")
                L.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|")
                for tag in tags:
                    for k, _x0, _x2, ev in rows_by_tag[tag]:
                        L.append(
                            f"| `{tag}` | {k[1]} | {k[2]} | {k[3]} | {_fmt_f(ev['t030_us'])} | {_fmt_f(ev['tv2_us'])} | "
                            f"{_fmt_spd(ev['speedup'])} | {_fmt_f(ev['theoretical_floor_us'])} | {_fmt_roof(ev)} | "
                            f"{_fmt_l2(ev)} | {_fmt_diag_sm(ev)} | {_fmt_verdict(ev)} |"
                        )
                L.append("\n</details>\n")
        if not any_rows:
            L.append("*(no dense GEMM JSONL files found)*\n")
    return L


def _render_section_mlp_fwd(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## 2. Dense MLP Forward Block (Qwen3-4B SwiGLU BSFP8 & MXFP8)", ""]
    H, INTER = 2560, 9728
    for card, label, _ in active_cards:
        cd = all_data[card]
        L.append(f"### 2.{card.upper()} — {label}")
        L.append("")
        if not cd["exists"]:
            L.append("*(not run / missing)*\n")
            continue
        _, r0 = cd["mlp"]["030"]
        _, r2 = cd["mlp"]["v2"]
        if not r0 and not r2:
            L.append("*(no MLP forward JSONL found)*\n")
            continue
        m0 = {x.get("M"): x for x in r0 if "M" in x}
        m2 = {x.get("M"): x for x in r2 if "M" in x}
        precs = ("bsfp8",) if card == "h200" else ("mxfp8", "bsfp8")
        for prec in precs:
            op_bucket = "2a. Dense MLP Forward — MXFP8" if prec == "mxfp8" else "2b. Dense MLP Forward — BSFP8"
            L.append(f"#### Precision `{prec}`")
            L.append("")
            L.append("| M | 0.3.0 µs | V2 µs | Speedup | Floor µs | Accept Roof% | L2 | Diag SM / Live MFU | V2 cos | Verdict |")
            L.append("|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|:---:|")
            evs = []
            for m in sorted(set(m0) | set(m2)):
                x0, x2 = m0.get(m, {}), m2.get(m, {})
                p0 = x0.get(prec) if isinstance(x0.get(prec), dict) else {}
                p2 = x2.get(prec) if isinstance(x2.get(prec), dict) else {}
                u0 = p0.get("graph_us")
                u2 = p2.get("graph_us")
                flops = 2.0 * int(m) * (2 * INTER * H + H * INTER)
                if prec == "bsfp8":
                    w_bytes = _bsfp8_weight_bytes(2 * INTER, H) + _bsfp8_weight_bytes(H, INTER)
                else:
                    w_bytes = int((2 * INTER * H + H * INTER) * (33 / 32))
                io_b = int(int(m) * H * 4 + w_bytes)
                ev = _eval_cell(
                    cd,
                    operator=op_bucket,
                    cell_label=f"mlp_fwd ({prec}) M={m}",
                    t030=u0, tv2=u2, flops=flops, io_bytes=io_b, row_v2=p2,
                )
                evs.append(ev)
                L.append(
                    f"| {m} | {_fmt_f(u0)} | {_fmt_f(u2)} | {_fmt_spd(ev['speedup'])} | "
                    f"{_fmt_f(ev['theoretical_floor_us'])} | {_fmt_roof(ev)} | {_fmt_l2(ev)} | "
                    f"{_fmt_diag_sm(ev)} | {_fmt_f(p2.get('cos'), 4)} | {_fmt_verdict(ev)} |"
                )
            pw_s, gm_s = _pointwise_bucket_summary(evs)
            L.append(f"\n- **Pointwise**: {pw_s} | Geomean (diag): {gm_s}\n")
    return L


def _render_section_issue12(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## 3. Dense High-Level API & Epilogues (`fso.dense.linear`, `linear_quantized`, Issue #12)", ""]
    for card, label, _ in active_cards:
        cd = all_data[card]
        L.append(f"### 3.{card.upper()} — {label}")
        L.append("")
        if not cd["exists"]:
            L.append("*(not run / missing)*\n")
            continue
        _, r0 = cd["issue12"]["030"]
        _, r2 = cd["issue12"]["v2"]
        if not r0 and not r2:
            L.append("*(no Issue #12 roles JSONL found)*\n")
            continue
        i0 = _index_issue12_roles(r0)
        i2 = _index_issue12_roles(r2)

        # Evaluate EVERY (role, M, arm) pointwise!
        all_evs: list[dict] = []
        role_arms = ("fso_today", "fso_epi", "fso_epi_2b", "fso_q_2b", "fso_quant")
        for role, m in sorted(set(i0) | set(i2)):
            row0, row2 = i0.get((role, m), {}), i2.get((role, m), {})
            ref = row2 or row0
            N, K = int(ref.get("N", 0)), int(ref.get("K", 0))
            for arm in role_arms:
                u0 = _arm_us(row0, arm)
                u2 = _arm_us(row2, arm)
                if u0 is None or u2 is None:
                    continue
                if arm == "fso_quant":
                    flops = 0.0
                    io_b = int(m * K * 3)
                else:
                    flops = 2.0 * m * N * K
                    w_b = _bsfp8_weight_bytes(N, K) if card == "h200" else int(N * K * (33 / 32))
                    io_b = int(w_b + m * K * 2 + m * N * (1 if arm == "fso_q_2b" else 2))
                arm_d2 = (row2.get("arms") or {}).get(arm, {})
                ev = _eval_cell(
                    cd,
                    operator="3. Dense API & Epilogues (Issue #12)",
                    cell_label=f"{role}/{arm} M={m} ({N}x{K})",
                    t030=u0, tv2=u2, flops=flops, io_bytes=io_b, row_v2=arm_d2,
                )
                all_evs.append(ev)

        pw_s, gm_s = _pointwise_bucket_summary(all_evs)
        L.append(f"- **All Role × Arm Pointwise**: {pw_s} | Geomean (diag): {gm_s}\n")

        # Audio Tower composite across all tower rungs
        tower_ms = sorted({m for (role, m) in (set(i0) | set(i2)) if role == "q"})
        if tower_ms:
            L.append("#### Audio Tower Composite (32L + Head, ms)")
            L.append("")
            L.append("| M | `fso_today` 0.3.0 / V2 (Spd) | `fso_epi` 0.3.0 / V2 (Spd) | `fso_best_fsoquant` 0.3.0 / V2 (Spd) | `fso_best_producerquant` 0.3.0 / V2 (Spd) |")
            L.append("|---:|:---:|:---:|:---:|:---:|")
            for m in tower_ms:
                c0 = _compute_tower_composites(i0, m)
                c2 = _compute_tower_composites(i2, m)

                def pair(k: str) -> str:
                    v0 = c0[k] / 1000.0 if c0[k] is not None else None
                    v2 = c2[k] / 1000.0 if c2[k] is not None else None
                    if v0 is None and v2 is None:
                        return "n/a"
                    return f"{_fmt_f(v0, 3)} / {_fmt_f(v2, 3)} ({_fmt_spd(_spd(v0, v2))})"

                L.append(
                    f"| {m} | {pair('fso_today')} | {pair('fso_epi')} | "
                    f"{pair('fso_best_fsoquant')} | {pair('fso_best_producerquant')} |"
                )
            L.append("")

        L.append(f"<details><summary>All Issue #12 role × arm pointwise cells ({len(all_evs)} cells)</summary>\n")
        L.append("| Role / Arm / Shape | 0.3.0 µs | V2 µs | Speedup | Floor µs | Accept Roof% | L2 | Diag SM / Live MFU | Verdict |")
        L.append("|:---|---:|---:|---:|---:|---:|:---:|:---:|:---:|")
        for ev in all_evs:
            L.append(
                f"| `{ev['cell']}` | {_fmt_f(ev['t030_us'])} | {_fmt_f(ev['tv2_us'])} | {_fmt_spd(ev['speedup'])} | "
                f"{_fmt_f(ev['theoretical_floor_us'])} | {_fmt_roof(ev)} | {_fmt_l2(ev)} | "
                f"{_fmt_diag_sm(ev)} | {_fmt_verdict(ev)} |"
            )
        L.append("\n</details>\n")
    return L


def _render_section_moe(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## 4. MoE Grouped GEMM & Full MoE Layer (Family B `30A3` & Family C `35A3`)", ""]
    suites = [
        ("30a3_uniform", "Family B (30A3) Uniform", 128, 2048, 768),
        ("35a3_uniform", "Family C (35A3) Uniform", 256, 2048, 512),
        ("35a3_shared", "Family C (35A3) Shared Expert", 256, 2048, 512),
        ("30a3_skew", "Family B (30A3) Skew", 128, 2048, 768),
        ("35a3_skew", "Family C (35A3) Skew", 256, 2048, 512),
        ("30a3_padded", "Family B (30A3) Padded", 128, 2048, 768),
        ("35a3_padded", "Family C (35A3) Padded", 256, 2048, 512),
        ("30a3_ep2", "Family B (30A3) EP=2", 64, 2048, 768),
        ("35a3_ep2", "Family C (35A3) EP=2", 128, 2048, 512),
    ]
    for card, label, _ in active_cards:
        cd = all_data[card]
        L.append(f"### 4.{card.upper()} — {label}")
        L.append("")
        if not cd["exists"]:
            L.append("*(not run / missing)*\n")
            continue

        L.append("| Suite | Impl / Proj | Cells | Pointwise (PASS/FAIL, Min Spd) | Geomean (diag) | Peak V2 TF | Min V2 cos |")
        L.append("|:---|:---|---:|:---|---:|---:|---:|")
        all_suite_evs: list[tuple[str, list[dict]]] = []
        for skey, slabel, E_loc, H, INTER in suites:
            _, r0 = cd["moe"]["030"][skey]
            _, r2 = cd["moe"]["v2"][skey]
            if not r0 and not r2:
                continue
            groups = sorted({(x.get("impl"), x.get("proj")) for x in (r0 + r2) if "us" in x})
            for impl, proj in groups:
                m0 = {(x.get("M"), x.get("live")): x for x in r0 if x.get("impl") == impl and x.get("proj") == proj and "us" in x}
                m2 = {(x.get("M"), x.get("live")): x for x in r2 if x.get("impl") == impl and x.get("proj") == proj and "us" in x}
                evs, tfs, coss = [], [], []
                for k in sorted(set(m0) | set(m2), key=lambda t: (t[0] or 0, t[1] or 0)):
                    x0, x2 = m0.get(k, {}), m2.get(k, {})
                    u0, u2 = x0.get("us"), x2.get("us")
                    M = int(k[0])
                    live = k[1]
                    pairs = int(x2.get("pairs") or ((int(live) if live is not None else M) * 8))
                    if proj == "gate_up":
                        flops = 2.0 * pairs * (2 * INTER) * H
                    elif proj == "down":
                        flops = 2.0 * pairs * H * INTER
                    else:
                        flops = 2.0 * pairs * (2 * INTER * H + H * INTER)
                    # Infer active IO bytes from w_gbps * us if recorded, else analytical estimate
                    if isinstance(x2.get("w_gbps"), (int, float)) and isinstance(u2, (int, float)) and u2 > 0:
                        io_b = int(x2["w_gbps"] * u2 * 1e3 + M * H * 4)
                    else:
                        act_e = min(E_loc, max(1, pairs))
                        if "bsfp8" in str(impl) or card == "h200":
                            e_wb = _bsfp8_weight_bytes(2 * INTER, H) + _bsfp8_weight_bytes(H, INTER)
                            io_b = int(act_e * e_wb + M * H * 4)
                        else:
                            io_b = int(act_e * (2 * INTER * H + H * INTER) * (33 / 32) + M * H * 4)
                    lbl = f"{skey}/{impl}/{proj} M={M}" + (f"/L={live}" if live is not None else "")
                    ev = _eval_cell(
                        cd,
                        operator="4. MoE Grouped GEMM & Layer",
                        cell_label=lbl,
                        t030=u0, tv2=u2, flops=flops, io_bytes=io_b, row_v2=x2,
                    )
                    evs.append(ev)
                    if isinstance(x2.get("tflops"), (int, float)):
                        tfs.append(x2["tflops"])
                    if isinstance(x2.get("cos"), (int, float)):
                        coss.append(x2["cos"])
                pw_s, gm_s = _pointwise_bucket_summary(evs)
                L.append(
                    f"| {slabel} | `{impl}` / `{proj}` | {len(evs)} | {pw_s} | {gm_s} | "
                    f"{_fmt_f(max(tfs) if tfs else None, 1)} | {_fmt_f(min(coss) if coss else None, 4)} |"
                )
                all_suite_evs.append((f"{slabel} (`{impl}` / `{proj}`)", evs))
        L.append("")
        if not all_suite_evs:
            L.append("*(no MoE JSONL files found)*\n")
            continue

        for title_s, evs in all_suite_evs:
            L.append(f"<details><summary>Detailed {title_s} ({len(evs)} cells)</summary>\n")
            L.append("| Cell | 0.3.0 µs | V2 µs | Speedup | Floor µs | Accept Roof% | L2 | Diag SM / Live MFU | Verdict |")
            L.append("|:---|---:|---:|---:|---:|---:|:---:|:---:|:---:|")
            for ev in evs:
                L.append(
                    f"| `{ev['cell']}` | {_fmt_f(ev['t030_us'])} | {_fmt_f(ev['tv2_us'])} | {_fmt_spd(ev['speedup'])} | "
                    f"{_fmt_f(ev['theoretical_floor_us'])} | {_fmt_roof(ev)} | {_fmt_l2(ev)} | "
                    f"{_fmt_diag_sm(ev)} | {_fmt_verdict(ev)} |"
                )
            L.append("\n</details>\n")
    return L


def _render_section_attention(all_data: dict[str, dict]) -> list[str]:
    L = ["## 5. MXFP8 Flash Attention (RTX 5090 `sm_120`)", ""]
    cd = all_data.get("5090")
    if not cd or not cd["exists"]:
        L.append("*(RTX 5090 results not present)*\n")
        return L

    # 5.1 & 5.2 Contiguous Prefill (Causal & Non-Causal)
    for key, title in [("causal_decode", "5.1 Contiguous Prefill (Causal)"), ("noncausal", "5.2 Contiguous Prefill (Non-Causal)")]:
        _, r0 = cd["attn"]["030"][key]
        _, r2 = cd["attn"]["v2"][key]
        p0 = {(x["model"], x["B"], x["S"]): x for x in r0 if x.get("mode") == "prefill"}
        p2 = {(x["model"], x["B"], x["S"]): x for x in r2 if x.get("mode") == "prefill"}
        L.append(f"### {title}")
        L.append("")
        if not p0 and not p2:
            L.append("*(not run / missing)*\n")
            continue
        L.append("| Model | B | S | 0.3.0 µs | V2 µs | Speedup | Floor µs | Accept Roof% | L2 | Diag SM / Live MFU | V2 cos | Verdict |")
        L.append("|:---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|:---:|")
        evs = []
        for k in sorted(set(p0) | set(p2)):
            x0, x2 = p0.get(k, {}), p2.get(k, {})
            ref = x2 or x0
            B, S = int(k[1]), int(k[2])
            Hq, Hkv, D = int(ref.get("H_q", 32)), int(ref.get("H_kv", 8)), int(ref.get("D", 128))
            causal = bool(ref.get("causal", key == "causal_decode"))
            flops = 4.0 * B * S * S * Hq * D * (0.5 if causal else 1.0)
            io_b = int(x2.get("total_io_bytes") or (B * S * (Hq * 3 + 2 * Hkv) * D))
            ev = _eval_cell(
                cd,
                operator="5. MXFP8 Flash Attention",
                cell_label=f"prefill_{'c' if causal else 'nc'} {k[0]} B={B} S={S}",
                t030=x0.get("mxfp8_us"), tv2=x2.get("mxfp8_us"),
                flops=flops, io_bytes=io_b, row_v2=x2,
            )
            evs.append(ev)
            L.append(
                f"| {k[0]} | {B} | {S} | {_fmt_f(ev['t030_us'], 1)} | {_fmt_f(ev['tv2_us'], 1)} | "
                f"{_fmt_spd(ev['speedup'])} | {_fmt_f(ev['theoretical_floor_us'], 1)} | {_fmt_roof(ev)} | "
                f"{_fmt_l2(ev)} | {_fmt_diag_sm(ev)} | {_fmt_f(x2.get('cos'), 4)} | {_fmt_verdict(ev)} |"
            )
        pw_s, gm_s = _pointwise_bucket_summary(evs)
        L.append(f"\n- **Pointwise**: {pw_s} | Geomean (diag): {gm_s}\n")

    # 5.3 Paged Prefill / Extend
    L.append("### 5.3 Paged Prefill / Extend (15 sglang Shapes, `page_size=32`)")
    L.append("")
    _, e0 = cd["attn"]["030"]["extend"]
    _, e2 = cd["attn"]["v2"]["extend"]
    em0 = {x.get("shape"): x for x in e0 if "t_fso_us" in x}
    em2 = {x.get("shape"): x for x in e2 if "t_fso_us" in x}
    if em0 or em2:
        L.append("| Shape | Mode | 0.3.0 µs | V2 µs | Speedup | Floor µs | Accept Roof% | L2 | Diag SM / Live MFU | V2 cos | Verdict |")
        L.append("|:---|:---:|---:|---:|---:|---:|---:|:---:|:---:|---:|:---:|")
        evs = []
        for sh in [x.get("shape") for x in (e2 or e0) if "shape" in x]:
            x0, x2 = em0.get(sh, {}), em2.get(sh, {})
            u0, u2 = x0.get("t_fso_us"), x2.get("t_fso_us")
            flops = (float(x2["tflops_fso"]) * float(u2) * 1e6) if (isinstance(x2.get("tflops_fso"), (int, float)) and isinstance(u2, (int, float))) else 0.0
            io_b = int(x2.get("total_io_bytes") or 0)
            ev = _eval_cell(
                cd,
                operator="5. MXFP8 Flash Attention",
                cell_label=f"extend/{sh}",
                t030=u0, tv2=u2, flops=flops, io_bytes=io_b, row_v2=x2,
            )
            evs.append(ev)
            L.append(
                f"| `{sh}` | {(x2 or x0).get('mode', '—')} | {_fmt_f(u0, 1)} | {_fmt_f(u2, 1)} | "
                f"{_fmt_spd(ev['speedup'])} | {_fmt_f(ev['theoretical_floor_us'], 1)} | {_fmt_roof(ev)} | "
                f"{_fmt_l2(ev)} | {_fmt_diag_sm(ev)} | {_fmt_f(x2.get('cos'), 4)} | {_fmt_verdict(ev)} |"
            )
        pw_s, gm_s = _pointwise_bucket_summary(evs)
        L.append(f"\n- **Pointwise**: {pw_s} | Geomean (diag): {gm_s}\n")
    else:
        L.append("*(not run / missing)*\n")

    # 5.4 Paged Decode Table (CUDA Graph + Eager)
    L.append("### 5.4 Paged Decode Attention — CUDA-Graph & Eager (`bench_decode_table_5090.py`)")
    L.append("")
    _, d0 = cd["attn"]["030"]["decode_table"]
    _, d2 = cd["attn"]["v2"]["decode_table"]
    dm0 = {(x.get("model"), x.get("B"), x.get("S")): x for x in d0 if "graph_us" in x}
    dm2 = {(x.get("model"), x.get("B"), x.get("S")): x for x in d2 if "graph_us" in x}
    if dm0 or dm2:
        L.append("| Model (Hq/Hkv/D) | (B, S) | Mode | 0.3.0 µs | V2 µs | Speedup | Floor µs | Accept Roof% | L2 | Diag SM / Live MFU | V2 cos | Verdict |")
        L.append("|:---|---:|:---:|---:|---:|---:|---:|---:|:---:|:---:|---:|:---:|")
        g_evs, e_evs = [], []
        for k in sorted(set(dm0) | set(dm2), key=lambda t: (t[1], t[2], t[0])):
            x0, x2 = dm0.get(k, {}), dm2.get(k, {})
            ref = x2 or x0
            B, S = int(k[1]), int(k[2])
            Hq, Hkv, D = int(ref.get("H_q", 32)), int(ref.get("H_kv", 8)), int(ref.get("D", 128))
            flops = 4.0 * B * S * Hq * D
            io_b = int(x2.get("total_io_bytes") or x2.get("kv_bytes") or (2 * B * S * Hkv * D))
            cfg = f"{ref.get('model')} ({Hq}/{Hkv}/{D})"

            ev_g = _eval_cell(
                cd,
                operator="5. MXFP8 Flash Attention",
                cell_label=f"decode_graph {ref.get('model')} ({B},{S})",
                t030=x0.get("graph_us"), tv2=x2.get("graph_us"),
                flops=flops, io_bytes=io_b, row_v2=x2,
            )
            g_evs.append(ev_g)
            L.append(
                f"| {cfg} | ({B}, {S}) | Graph | {_fmt_f(ev_g['t030_us'])} | {_fmt_f(ev_g['tv2_us'])} | "
                f"{_fmt_spd(ev_g['speedup'])} | {_fmt_f(ev_g['theoretical_floor_us'])} | {_fmt_roof(ev_g)} | "
                f"{_fmt_l2(ev_g)} | {_fmt_diag_sm(ev_g)} | {_fmt_f(x2.get('cos'), 4)} | {_fmt_verdict(ev_g)} |"
            )

            ev_e = _eval_cell(
                cd,
                operator="5. MXFP8 Flash Attention (Eager)",
                cell_label=f"decode_eager {ref.get('model')} ({B},{S})",
                t030=x0.get("eager_us"), tv2=x2.get("eager_us"),
                flops=flops, io_bytes=io_b, cold_bytes=io_b, row_v2={"l2_hot": False},
                regime_override="launch",  # Eager mode is host-dispatch bound; judge strictly on V2 <= 0.3.0
            )
            e_evs.append(ev_e)
            L.append(
                f"| {cfg} | ({B}, {S}) | Eager | {_fmt_f(ev_e['t030_us'])} | {_fmt_f(ev_e['tv2_us'])} | "
                f"{_fmt_spd(ev_e['speedup'])} | {_fmt_f(ev_e['theoretical_floor_us'])} | {_fmt_roof(ev_e)} | "
                f"EAGER | — | {_fmt_f(x2.get('cos'), 4)} | {_fmt_verdict(ev_e)} |"
            )
        pw_g, gm_g = _pointwise_bucket_summary(g_evs)
        pw_e, gm_e = _pointwise_bucket_summary(e_evs)
        L.append(f"\n- **CUDA-Graph Pointwise**: {pw_g} | Geomean (diag): {gm_g}")
        L.append(f"- **Eager Mode Pointwise**: {pw_e} | Geomean (diag): {gm_e}\n")
    else:
        L.append("*(not run / missing)*\n")

    # 5.5 Paged Decode V1 Sweep
    _, cd0 = cd["attn"]["030"]["causal_decode"]
    _, cd2 = cd["attn"]["v2"]["causal_decode"]
    dec0 = {(x["model"], x["B"], x["KV"]): x for x in cd0 if x.get("mode") == "decode"}
    dec2 = {(x["model"], x["B"], x["KV"]): x for x in cd2 if x.get("mode") == "decode"}
    if dec0 or dec2:
        L.append("### 5.5 Paged Decode V1 Sweep (`bench_qwen3_llama3.py`)")
        L.append("")
        L.append("| Model | B | KV | 0.3.0 µs | V2 µs | Speedup | Floor µs | Accept Roof% | L2 | Diag SM / Live MFU | V2 cos | Verdict |")
        L.append("|:---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|:---:|")
        evs = []
        for k in sorted(set(dec0) | set(dec2)):
            x0, x2 = dec0.get(k, {}), dec2.get(k, {})
            ref = x2 or x0
            B, KV = int(k[1]), int(k[2])
            Hq, Hkv, D = int(ref.get("H_q", 32)), int(ref.get("H_kv", 8)), int(ref.get("D", 128))
            flops = 4.0 * B * KV * Hq * D
            io_b = int(x2.get("total_io_bytes") or (2 * B * KV * Hkv * D))
            ev = _eval_cell(
                cd,
                operator="5. MXFP8 Flash Attention",
                cell_label=f"decode_sweep {k[0]} B={B} KV={KV}",
                t030=x0.get("mxfp8_us"), tv2=x2.get("mxfp8_us"),
                flops=flops, io_bytes=io_b, row_v2=x2,
            )
            evs.append(ev)
            L.append(
                f"| {k[0]} | {B} | {KV} | {_fmt_f(ev['t030_us'], 1)} | {_fmt_f(ev['tv2_us'], 1)} | "
                f"{_fmt_spd(ev['speedup'])} | {_fmt_f(ev['theoretical_floor_us'], 1)} | {_fmt_roof(ev)} | "
                f"{_fmt_l2(ev)} | {_fmt_diag_sm(ev)} | {_fmt_f(x2.get('cos'), 4)} | {_fmt_verdict(ev)} |"
            )
        pw_s, gm_s = _pointwise_bucket_summary(evs)
        L.append(f"\n- **Pointwise**: {pw_s} | Geomean (diag): {gm_s}\n")
    return L


def _render_section_quant(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## 6. Quantization & MoE Router TopK", ""]
    for card, label, _ in active_cards:
        cd = all_data[card]
        L.append(f"### 6.{card.upper()} — {label}")
        L.append("")
        if not cd["exists"]:
            L.append("*(not run / missing)*\n")
            continue
        _, r0 = cd["quant"]["030"]
        _, r2 = cd["quant"]["v2"]
        if not r0 and not r2:
            L.append("*(no quant JSONL found)*\n")
            continue
        m0 = {(x.get("op"), x.get("M"), x.get("K")): x for x in r0 if "us" in x}
        m2 = {(x.get("op"), x.get("M"), x.get("K")): x for x in r2 if "us" in x}
        ops = sorted({k[0] for k in (set(m0) | set(m2)) if k[0]})

        all_evs_by_op: dict[str, list[dict]] = {}
        L.append("| Operator | Shapes | Pointwise (PASS/FAIL, Min Spd) | Geomean (diag) | Peak Valid Cold-L2 GB/s |")
        L.append("|:---|---:|:---|---:|---:|")
        for op in ops:
            keys = sorted([k for k in (set(m0) | set(m2)) if k[0] == op], key=lambda t: (t[1], t[2]))
            evs, valid_gbps = [], []
            for k in keys:
                x0, x2 = m0.get(k, {}), m2.get(k, {})
                io_b = int(x2.get("io_bytes") or x0.get("io_bytes") or 0)
                flops = (2.0 * int(k[1]) * int(k[2]) * int(x2.get("H", 2048))) if op == "moe_router_topk" else 0.0
                ev = _eval_cell(
                    cd,
                    operator="6. Quantization & MoE Router TopK",
                    cell_label=f"{op} M={k[1]} K={k[2]}",
                    t030=x0.get("us"), tv2=x2.get("us"),
                    flops=flops, io_bytes=io_b, row_v2=x2, use_bf16_peak=True,
                )
                evs.append(ev)
                if not ev["l2_hot"] and not ev["sanity_alarm"] and isinstance(ev.get("gbps"), (int, float)):
                    valid_gbps.append(ev["gbps"])
            all_evs_by_op[op] = evs
            pw_s, gm_s = _pointwise_bucket_summary(evs)
            L.append(f"| `{op}` | {len(keys)} | {pw_s} | {gm_s} | {_fmt_f(max(valid_gbps) if valid_gbps else None, 1)} |")
        L.append("")

        L.append(f"<details><summary>Detailed Quantization & Router table ({label})</summary>\n")
        L.append("| Operator | M | K | 0.3.0 µs | V2 µs | Speedup | V2 GB/s | Floor µs | Accept Roof% | L2 | Diag SM / Live MFU | Verdict |")
        L.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|")
        for op in ops:
            keys = sorted([k for k in (set(m0) | set(m2)) if k[0] == op], key=lambda t: (t[1], t[2]))
            for k, ev in zip(keys, all_evs_by_op[op]):
                gbps_s = "INVALID" if ev.get("sanity_alarm") else (_fmt_f(ev.get("gbps"), 1) if not ev.get("l2_hot") else f"{_fmt_f(ev.get('gbps'), 1)}*")
                L.append(
                    f"| `{op}` | {k[1]} | {k[2]} | {_fmt_f(ev['t030_us'])} | {_fmt_f(ev['tv2_us'])} | "
                    f"{_fmt_spd(ev['speedup'])} | {gbps_s} | {_fmt_f(ev['theoretical_floor_us'])} | "
                    f"{_fmt_roof(ev)} | {_fmt_l2(ev)} | {_fmt_diag_sm(ev)} | {_fmt_verdict(ev)} |"
                )
        L.append("\n</details>\n")
    return L


def _render_section_cupti(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## 7. Composite Chains & CUPTI Per-Kernel Breakdown (PDL On vs `FSO_DISABLE_PDL=1`)", ""]
    L.append(
        "> **DD-931 Methodology Note**: With PDL enabled (`pdl_on`), kernels overlap via "
        "`griddepcontrol.launch_dependents`/`wait`, so CUPTI per-kernel durations include CTA wait time "
        "and `cupti_sum_us` can exceed wall-clock `graph_us`. `FSO_DISABLE_PDL=1` (`pdl_off`) isolates "
        "pure per-kernel execution time."
    )
    L.append("")

    for card, label, _ in active_cards:
        cd = all_data[card]
        L.append(f"### 7.{card.upper()} — {label}")
        L.append("")
        c0 = cd["cupti"].get("030")
        c2 = cd["cupti"].get("v2")
        if not c0 and not c2:
            L.append("*(no CUPTI breakdown JSON found)*\n")
            continue

        # Audio Tower 32L
        t0 = {(x.get("M"), x.get("mode"), x.get("pdl_mode")): x for x in (c0.get("audio_tower_32l", []) if c0 else [])}
        t2 = {(x.get("M"), x.get("mode"), x.get("pdl_mode")): x for x in (c2.get("audio_tower_32l", []) if c2 else [])}
        if t0 or t2:
            L.append("#### Audio Tower 32-Layer Composite (0.3.0 / V2 Side-by-Side, µs)")
            L.append("")
            L.append(
                "| M | Mode | PDL | 0.3.0 µs | V2 µs | Speedup | Floor µs | Accept Roof% | L2 | "
                "CUPTI Sum 0.3.0/V2 | GEMM 0.3.0/V2 | Quant 0.3.0/V2 | Verdict |"
            )
            L.append("|---:|:---|:---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|")
            for k in sorted(set(t0) | set(t2), key=lambda x: (x[0] or 0, x[1] or "", 0 if x[2] == "pdl_on" else 1)):
                x0, x2 = t0.get(k, {}), t2.get(k, {})
                if ("na" in x0 or not x0) and ("na" in x2 or not x2) and "graph_us" not in x0 and "graph_us" not in x2:
                    L.append(f"| {k[0]} | `{k[1]}` | `{k[2]}` | n/a | n/a | — | — | — | — | — | — | — | — |")
                    continue
                M = int(k[0])
                flops = 2.0 * M * (32 * (4 * 1280 * 1280 + 2 * 5120 * 1280) + 1280 * 7680 + 1280 * 1280 + 2048 * 1280)
                if card == "h200":
                    w_bytes = (
                        32 * (4 * _bsfp8_weight_bytes(1280, 1280) + _bsfp8_weight_bytes(5120, 1280) + _bsfp8_weight_bytes(1280, 5120))
                        + _bsfp8_weight_bytes(1280, 7680) + _bsfp8_weight_bytes(1280, 1280) + _bsfp8_weight_bytes(2048, 1280)
                    )
                else:
                    w_bytes = int((32 * (4 * 1280 * 1280 + 2 * 5120 * 1280) + 1280 * 7680 + 1280 * 1280 + 2048 * 1280) * (33 / 32))
                ev = _eval_cell(
                    cd,
                    operator="7. Composite Chains (CUPTI PDL-On Graph)",
                    cell_label=f"audio_tower_32l {k[1]} M={M} ({k[2]})",
                    t030=x0.get("graph_us"), tv2=x2.get("graph_us"),
                    flops=flops, io_bytes=w_bytes, cold_bytes=w_bytes,
                    row_v2=x2, record_audit=(k[2] == "pdl_on"),
                )
                cu0 = _reaggregate_cupti_categories(x0, "audio_tower_32l")
                cu2 = _reaggregate_cupti_categories(x2, "audio_tower_32l")
                L.append(
                    f"| {M} | `{k[1]}` | `{k[2]}` | {_fmt_f(ev['t030_us'], 1)} | {_fmt_f(ev['tv2_us'], 1)} | "
                    f"{_fmt_spd(ev['speedup'])} | {_fmt_f(ev['theoretical_floor_us'], 1)} | {_fmt_roof(ev)} | "
                    f"{_fmt_l2(ev)} | {_fmt_f(x0.get('cupti_sum_us'), 1)}/{_fmt_f(x2.get('cupti_sum_us'), 1)} | "
                    f"{_fmt_f(cu0.get('GEMM'), 1)}/{_fmt_f(cu2.get('GEMM'), 1)} | "
                    f"{_fmt_f(cu0.get('Quant'), 1)}/{_fmt_f(cu2.get('Quant'), 1)} | {_fmt_verdict(ev)} |"
                )
            L.append("")

        # Qwen3.5-35B-A3B 40L
        q0 = {(x.get("case_id"), x.get("pdl_mode")): x for x in (c0.get("qwen35_35a3_40l", []) if c0 else [])}
        q2 = {(x.get("case_id"), x.get("pdl_mode")): x for x in (c2.get("qwen35_35a3_40l", []) if c2 else [])}
        if q0 or q2:
            L.append("#### Qwen3.5-35B-A3B 40-Layer Operator Chain (0.3.0 / V2 Side-by-Side)")
            L.append("")
            L.append(
                "| Case | PDL | 0.3.0 µs | V2 µs | Speedup | Floor µs | Accept Roof% | L2 | "
                "Dense 0.3.0/V2 ms | MoE 0.3.0/V2 ms | Routing 0.3.0/V2 ms | Verdict |"
            )
            L.append("|:---|:---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|")
            order_map = {"M1": 0, "M256": 1, "M4096": 2, "padded_256_1": 3}
            for k in sorted(set(q0) | set(q2), key=lambda x: (order_map.get(x[0], 9), x[0] or "", 0 if x[1] == "pdl_on" else 1)):
                x0, x2 = q0.get(k, {}), q2.get(k, {})
                ref = x2 or x0
                M = int(ref.get("M", 1))
                live = ref.get("live")
                eff_live = int(live) if live is not None else M
                H, I_moe, I_sh, E, topk, n_l = 2048, 512, 512, 256, 8, 40
                dense_f = 2.0 * M * (10 * (9216 * H + H * 4096) + 30 * (12288 * H + H * 4096) + n_l * (2 * I_sh * H + H * I_sh))
                moe_f = n_l * 2.0 * (eff_live * topk) * (2 * I_moe * H + H * I_moe)
                est_e = min(E, max(1, int(round(E * (1.0 - (1.0 - topk / E) ** eff_live)))))
                if card == "h200":
                    dense_w = (
                        10 * (_bsfp8_weight_bytes(9216, H) + _bsfp8_weight_bytes(H, 4096))
                        + 30 * (_bsfp8_weight_bytes(12288, H) + _bsfp8_weight_bytes(H, 4096))
                        + n_l * (_bsfp8_weight_bytes(2 * I_sh, H) + _bsfp8_weight_bytes(H, I_sh))
                    )
                    moe_w = int(n_l * est_e * (_bsfp8_weight_bytes(2 * I_moe, H) + _bsfp8_weight_bytes(H, I_moe)))
                else:
                    dense_w = int((10 * (9216 * H + H * 4096) + 30 * (12288 * H + H * 4096) + n_l * (2 * I_sh * H + H * I_sh)) * (33 / 32))
                    moe_w = int(n_l * est_e * (2 * I_moe * H + H * I_moe) * (33 / 32))
                ev = _eval_cell(
                    cd,
                    operator="7. Composite Chains (CUPTI PDL-On Graph)",
                    cell_label=f"qwen35_35a3_40l {k[0]} ({k[1]})",
                    t030=x0.get("graph_us"), tv2=x2.get("graph_us"),
                    flops=dense_f + moe_f, io_bytes=dense_w + moe_w, cold_bytes=dense_w + moe_w,
                    row_v2=x2, record_audit=(k[1] == "pdl_on"),
                )
                cu0 = _reaggregate_cupti_categories(x0, "qwen35_35a3_40l")
                cu2 = _reaggregate_cupti_categories(x2, "qwen35_35a3_40l")

                def _pm(v0, v2) -> str:
                    a = float(v0) / 1000.0 if isinstance(v0, (int, float)) else None
                    b = float(v2) / 1000.0 if isinstance(v2, (int, float)) else None
                    return f"{_fmt_f(a, 3)}/{_fmt_f(b, 3)}"

                L.append(
                    f"| `{k[0]}` | `{k[1]}` | {_fmt_f(ev['t030_us'], 1)} | {_fmt_f(ev['tv2_us'], 1)} | "
                    f"{_fmt_spd(ev['speedup'])} | {_fmt_f(ev['theoretical_floor_us'], 1)} | {_fmt_roof(ev)} | "
                    f"{_fmt_l2(ev)} | {_pm(cu0.get('Dense_GEMM'), cu2.get('Dense_GEMM'))} | "
                    f"{_pm(cu0.get('MoE_GEMM'), cu2.get('MoE_GEMM'))} | "
                    f"{_pm(cu0.get('MoE_Routing_Combine'), cu2.get('MoE_Routing_Combine'))} | {_fmt_verdict(ev)} |"
                )
            L.append("")
    return L


# ---------------------------------------------------------------------------
# Top-of-Report Sections: Executive Summary, Pointwise Regression Audit, ABBA, Rollup
# ---------------------------------------------------------------------------
def _render_executive_summary(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## Executive Summary Matrix (Pointwise-First: Operator × GPU Card)", ""]
    L.append(
        "Strict pointwise contract (`docs/perf/V2_POINTWISE_CONTRACT.md`): **`V2 <= 0.3.0`** on EVERY card, "
        "EVERY operator, EVERY shape. Geomean is shown strictly as secondary diagnostic telemetry and NEVER masks "
        "pointwise `< 1.00×` / `FAIL` regressions. Row 7 uses its own dedicated `composite_chains` parity suite."
    )
    L.append("")

    ops = [
        ("1a. Dense GEMM — MXFP8 (Blackwell)", ("dense_gemm",), ("linear_mxfp8",), ("1a. Dense GEMM — MXFP8",)),
        ("1b. Dense GEMM — BSFP8 (All Cards)", ("dense_gemm",), ("linear_fp8_bsfp8",), ("1b. Dense GEMM — BSFP8",)),
        ("2a. Dense MLP Forward — MXFP8 (Blackwell)", ("dense_mlp",), ("mlp_fwd_mxfp8",), ("2a. Dense MLP Forward — MXFP8",)),
        ("2b. Dense MLP Forward — BSFP8 (All Cards)", ("dense_mlp",), ("mlp_fwd_bsfp8",), ("2b. Dense MLP Forward — BSFP8",)),
        ("3. Dense API & Epilogues (Issue #12)", ("dense_api",), None, ("3. Dense API & Epilogues (Issue #12)",)),
        ("4. MoE Grouped GEMM & Layer (30A3/35A3)", ("moe_layer", "moe_grouped"), None, ("4. MoE Grouped GEMM & Layer",)),
        ("5. MXFP8 Flash Attention (sm_120)", ("attention",), None, ("5. MXFP8 Flash Attention", "5. MXFP8 Flash Attention (Eager)")),
        ("6. Quantization & MoE Router TopK", ("quant",), None, ("6. Quantization & MoE Router TopK",)),
        ("7. Composite Chains (CUPTI PDL-On Graph)", ("composite_chains",), None, ("7. Composite Chains (CUPTI PDL-On Graph)",)),
    ]

    hdr = ["Operator"]
    sep = [":---"]
    for _, label, _ in active_cards:
        hdr += [f"{label} Parity", f"{label} Pointwise (Worst)", f"{label} Geomean (diag)"]
        sep += [":---:", ":---", "---:"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("| " + " | ".join(sep) + " |")

    for op_label, par_fams, par_ops, audit_ops in ops:
        row = [op_label]
        for card, _, _ in active_cards:
            cd = all_data[card]
            is_na_card = (
                not cd["exists"]
                or (op_label.startswith("5.") and card != "5090")
                or ("Blackwell" in op_label and card == "h200")
            )
            if is_na_card:
                row += ["—", "—", "—"]
                continue
            par = _parity_summary(cd, par_fams, par_ops)
            recs = [r for r in cd["audit"] if r["operator"] in audit_ops]
            pw_s, gm_s = _pointwise_bucket_summary(recs)
            row += [par, pw_s, gm_s]
        L.append("| " + " | ".join(row) + " |")
    L.append("")

    # Cell Health Summary
    L.append("### Cell Health & Physical Sanity Summary")
    L.append("")
    L.append("| Card | 0.3.0 Ok / Err / n/a | V2 Ok / Err / n/a | V2 Sanity Alarms (>100% CF) | Total Audited | Pointwise PASS | TIE | **FAIL** | `< 1.00×` Cells |")
    L.append("|:---|:---:|:---:|---:|---:|---:|---:|---:|---:|")
    err_notes: list[str] = []
    for card, label, _ in active_cards:
        cd = all_data[card]
        if not cd["exists"]:
            L.append(f"| {label} | — | — | — | — | — | — | — | — |")
            continue
        hc = _count_card_errors(cd)
        h0, h2 = hc["030"], hc["v2"]
        aud = cd["audit"]
        n_pass = sum(1 for r in aud if r["verdict"] == "PASS")
        n_tie = sum(1 for r in aud if r["verdict"] == "TIE")
        n_fail = sum(1 for r in aud if r["verdict"] == "FAIL")
        n_lt1 = sum(1 for r in aud if isinstance(r.get("speedup"), (int, float)) and r["speedup"] < 1.0)
        n_alrm = sum(1 for r in aud if r.get("sanity_alarm"))
        L.append(
            f"| {label} | {h0['ok']} / {h0['errors']} / {h0['na']} | {h2['ok']} / {h2['errors']} / {h2['na']} | "
            f"{n_alrm} | {len(aud)} | {n_pass} | {n_tie} | **{n_fail}** | {n_lt1} |"
        )
        for arm_lbl, h in (("0.3.0", h0), ("V2", h2)):
            for s in h["samples"]:
                err_notes.append(f"- `{label}` ({arm_lbl}): `{s}`")
    L.append("")
    if err_notes:
        L.append("**Errored Cell Samples:**")
        L.extend(err_notes[:12])
        L.append("")
    return L


def _render_pointwise_regression_audit(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    """Dedicated Pointwise Regression Audit explicitly listing ALL < 1.00x and FAIL cells per card."""
    L = ["## Pointwise Regression Audit (ALL `< 1.00×`, `FAIL`, and Physically Invalid Cells)", ""]
    L.append(
        "Every single cell where `Speedup < 1.00×`, `Verdict == FAIL`, or `Sanity Alarm / L2-Hot Invalid` "
        "is explicitly enumerated below, sorted by worst speedup first. Nothing is hidden behind Geomean."
    )
    L.append("")

    for card, label, _ in active_cards:
        cd = all_data[card]
        L.append(f"### Regression Audit — {label}")
        L.append("")
        if not cd["exists"]:
            L.append("*(card results not present)*\n")
            continue
        aud = cd["audit"]
        bad = [
            r for r in aud
            if r.get("verdict") == "FAIL"
            or r.get("sanity_alarm")
            or (isinstance(r.get("speedup"), (int, float)) and r["speedup"] < 1.0)
        ]
        bad.sort(key=lambda r: (0 if r.get("sanity_alarm") else 1, r.get("speedup") if isinstance(r.get("speedup"), (int, float)) else -1.0))

        n_pass = sum(1 for r in aud if r["verdict"] == "PASS")
        n_tie = sum(1 for r in aud if r["verdict"] == "TIE")
        n_fail = sum(1 for r in aud if r["verdict"] == "FAIL")
        n_inv = sum(1 for r in aud if r.get("invalid_measurement"))
        L.append(
            f"- **Totals ({label})**: `{len(aud)}` audited cells — "
            f"**PASS={n_pass}**, **TIE={n_tie}**, **FAIL={n_fail}** (physically invalid={n_inv}), "
            f"flagged `< 1.00×` or `FAIL` rows: **`{len(bad)}`**"
        )
        L.append("")
        if not bad:
            L.append(f"- ZERO `< 1.00×` or `FAIL` cells on {label}!\n")
            continue

        L.append("| Operator | Workload / Cell | 0.3.0 µs | V2 µs | Speedup | Floor µs | Accept Roof% | L2 | Diag SM / Live MFU | Verdict (Reason) |")
        L.append("|:---|:---|---:|---:|---:|---:|---:|:---:|:---:|:---|")
        for r in bad:
            L.append(
                f"| {r['operator']} | `{r['cell']}` | {_fmt_f(r['t030_us'])} | {_fmt_f(r['tv2_us'])} | "
                f"{_fmt_spd(r['speedup'])} | {_fmt_f(r['theoretical_floor_us'])} | {_fmt_roof(r)} | "
                f"{_fmt_l2(r)} | {_fmt_diag_sm(r)} | {_fmt_verdict(r)} (`{r.get('verdict_reason', '')}`) |"
            )
        L.append("")

    return L


def _render_abba_section(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    any_abba = any(all_data[c]["abba"] for c, _, _ in active_cards if all_data[c]["exists"])
    if not any_abba:
        return []
    L = ["## Interleaved ABBA Cliff Confirmation (`bench_abba_cliffs.py`)", ""]
    for card, label, _ in active_cards:
        cd = all_data[card]
        if not cd["exists"] or not cd["abba"]:
            continue
        for abba in cd["abba"]:
            meta = abba.get("meta", {})
            smry = abba.get("summary", {})
            L.append(
                f"### ABBA — {label} (`{meta.get('rounds', '?')}` rounds A-B-B-A, "
                f"PASS={smry.get('PASS', 0)}, TIE={smry.get('TIE', 0)}, FAIL={smry.get('FAIL', 0)})"
            )
            L.append("")
            L.append("| Task | Point | 0.3.0 µs (CI95) | V2 µs (CI95) | Speedup | Floor µs | Accept Roof% | L2 | Diag SM / Live MFU | Verdict |")
            L.append("|:---|:---|---:|---:|---:|---:|---:|:---:|:---:|:---:|")
            for p in abba.get("points", []):
                if p.get("verdict") == "ERROR":
                    L.append(f"| `{p.get('task')}` | `{p.get('point_id')}` | ERR | ERR | — | — | — | — | — | **ERROR** |")
                    continue
                c0, c2 = p.get("t030_ci95") or {}, p.get("tv2_ci95") or {}
                s0 = f"{_fmt_f(p.get('t030_us'))} (±{_fmt_f(c0.get('ci95_half'))})"
                s2 = f"{_fmt_f(p.get('tv2_us'))} (±{_fmt_f(c2.get('ci95_half'))})"
                L.append(
                    f"| `{p.get('task')}` | `{p.get('point_id')}` | {s0} | {s2} | {_fmt_spd(p.get('speedup'))} | "
                    f"{_fmt_f(p.get('theoretical_floor_us'))} | {_fmt_roof(p)} | {_fmt_l2(p)} | "
                    f"{_fmt_diag_sm(p)} | {_fmt_verdict(p)} |"
                )
            L.append("")
    return L


def _render_section_parity(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## 8. Full 0.3.0 vs V2 Correctness Parity Gate (Per Card)", ""]
    for card, label, _ in active_cards:
        cd = all_data[card]
        L.append(f"### 8.{card.upper()} — {label}")
        L.append("")
        p = cd.get("parity")
        if not p:
            L.append("*(parity.json not present)*\n")
            continue
        m0 = p.get("meta_030", {})
        m2 = p.get("meta_v2", {})
        status = "ALL PASS" if p.get("all_pass") else "**FAILED**"
        L.append(
            f"- **Status**: {status} ({p.get('passed', 0)}/{p.get('total', 0)} passed, {p.get('failed', 0)} failed)\n"
            f"- **Device**: {m2.get('device', '?')} (`sm_{m2.get('sm', '?')}`)\n"
            f"- **0.3.0**: `{m0.get('fso_version')}` (`{m0.get('fso_file')}`)\n"
            f"- **V2**: `{m2.get('fso_version')}` (`{m2.get('fso_file')}`)\n"
        )
        res = p.get("results", [])
        fams = sorted({r.get("op_family") for r in res})
        L.append("| Op Family | Passed / Total | Min `cos(V2, 0.3.0)` | Max `rel_l2` | Worst `cos_delta` | NaN/Inf |")
        L.append("|:---|---:|---:|---:|---:|---:|")
        for fam in fams:
            fr = [r for r in res if r.get("op_family") == fam]
            ok_cnt = sum(1 for r in fr if r.get("pass"))
            min_cos = min((_clamp_cos(r["cos_v2_030"]) for r in fr if isinstance(r.get("cos_v2_030"), (int, float))), default=None)
            max_l2 = max((r["rel_l2_v2_030"] for r in fr if isinstance(r.get("rel_l2_v2_030"), (int, float))), default=None)
            deltas = [r["cos_delta"] for r in fr if isinstance(r.get("cos_delta"), (int, float))]
            min_d = min(deltas) if deltas else None
            nans = sum(1 for r in fr if r.get("has_nan_inf"))
            L.append(f"| `{fam}` | {ok_cnt}/{len(fr)} | {_fmt_f(min_cos, 6)} | {_fmt_f(max_l2, 5)} | {_fmt_f(min_d, 6)} | {nans} |")
        L.append("")

        failed_rows = [r for r in res if not r.get("pass")]
        if failed_rows:
            L.append("**Failed Parity Cases:**\n")
            L.append("| Family | Op | Case | `cos(V2,030)` | `rel_l2` | `cos_030` | `cos_v2` |")
            L.append("|:---|:---|:---|---:|---:|---:|---:|")
            for r in failed_rows:
                L.append(
                    f"| `{r['op_family']}` | `{r['op_name']}` | `{r['case_id']}` | "
                    f"{_fmt_f(_clamp_cos(r.get('cos_v2_030')), 6)} | {_fmt_f(r.get('rel_l2_v2_030'), 5)} | "
                    f"{_fmt_f(_clamp_cos(r.get('cos_030_ref')), 5)} | {_fmt_f(_clamp_cos(r.get('cos_v2_ref')), 5)} |"
                )
            L.append("")

        L.append(f"<details><summary>All {len(res)} parity cases on {label}</summary>\n")
        L.append("| Family | Op | Case | `cos(V2,030)` | `rel_l2` | `cos_030` | `cos_v2` | Bit-Exact | Status |")
        L.append("|:---|:---|:---|---:|---:|---:|---:|:---:|:---:|")
        for r in res:
            L.append(
                f"| `{r['op_family']}` | `{r['op_name']}` | `{r['case_id']}` | "
                f"{_fmt_f(_clamp_cos(r.get('cos_v2_030')), 6)} | {_fmt_f(r.get('rel_l2_v2_030'), 5)} | "
                f"{_fmt_f(_clamp_cos(r.get('cos_030_ref')), 5)} | {_fmt_f(_clamp_cos(r.get('cos_v2_ref')), 5)} | "
                f"{'Y' if r.get('bit_exact') else 'N'} | {'PASS' if r.get('pass') else '**FAIL**'} |"
            )
        L.append("\n</details>\n")
    return L


def _render_section_provenance(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    """Complete Provenance & Reproducibility Audit for both 0.3.0 and V2 on every card."""
    L = ["## 9. Complete Provenance & Reproducibility Audit", ""]
    for card, label, _ in active_cards:
        cd = all_data[card]
        L.append(f"### 9.{card.upper()} — {label}")
        L.append("")
        if not cd["exists"]:
            L.append("*(card results not present)*\n")
            continue

        man = cd.get("manifest") or {}
        par = cd.get("parity") or {}
        cal = cd["cal"]

        # Merge provenance from ab_manifest.json -> parity.json -> JSONL headers
        prov_by_arm: dict[str, dict[str, Any]] = {"030": {}, "v2": {}}
        for arm in ("030", "v2"):
            p_m = (man.get("provenance") or {}).get(arm) or {}
            p_p = (par.get("provenance") or {}).get(arm) or {}
            meta_p = par.get(f"meta_{arm}") or {}
            q_hdr, _ = cd["quant"].get(arm, ({}, []))
            p_q = q_hdr.get("_provenance") or {}
            merged = {}
            for src in (p_q, p_p, p_m):
                if isinstance(src, dict):
                    merged.update({k: v for k, v in src.items() if v is not None})
            if not merged.get("build_info"):
                merged["build_info"] = meta_p.get("build_info") or q_hdr.get("_build_info")
            if not merged.get("fso_version"):
                merged["fso_version"] = meta_p.get("fso_version") or q_hdr.get("_fso_version")
            if not merged.get("fso_file"):
                merged["fso_file"] = meta_p.get("fso_file") or q_hdr.get("_fso_file")
            if not merged.get("fso_path"):
                merged["fso_path"] = man.get(f"fso_{arm}_path") or par.get(f"fso_{arm}_path") or merged.get("fso_file")
            prov_by_arm[arm] = merged

        lock = man.get("lock") or par.get("lock") or (cd["quant"].get("v2", ({}, []))[0].get("_lock")) or {}
        cmdline = man.get("cmdline") or par.get("cmdline") or (cd["quant"].get("v2", ({}, []))[0].get("_cmdline"))

        L.append(f"- **Host**: `{man.get('hostname') or par.get('hostname') or '—'}`  |  **GPU UUID**: `{man.get('gpu_uuid') or '—'}`")
        L.append(
            f"- **Same-Session Calibration**: `copy_floor_gbps = {_fmt_f(cal['copy_floor_gbps'], 1)} GB/s`, "
            f"`empty_graph_floor_us = {_fmt_f(cal['empty_graph_floor_us'], 3)} µs/node`, "
            f"`L2 = {cal['l2_bytes']/(1024*1024):.1f} MiB`, `peak_dram = {cal['peak_dram_gbps']:.0f} GB/s`, "
            f"`peak_fp8_boost = {cal['peak_fp8_tflops']:.1f} TF @ {cal['boost_clk_mhz']:.0f} MHz`"
        )
        L.append(
            f"- **GPU Lock**: `flock_used = {lock.get('flock_used')}`, "
            f"`lock_wrapper = {lock.get('lock_wrapper') or '—'}`, "
            f"`expected = {lock.get('expected_lock_wrapper') or '—'}`"
        )
        if cmdline:
            L.append(f"- **Command**: `{cmdline}`")
        L.append("")

        L.append("| Arm | Path | Commit / Source ID | Source Tree SHA256 | `build_info` |")
        L.append("|:---:|:---|:---|:---|:---|")
        for arm, arm_lbl in (("030", "0.3.0"), ("v2", "V2")):
            pv = prov_by_arm[arm]
            commit = pv.get("fso_commit") or "—"
            if pv.get("git_branch"):
                commit = f"`{commit}` (branch `{pv['git_branch']}`, dirty=`{pv.get('git_dirty')}`)"
            else:
                commit = f"`{commit}`"
            src_sha = f"`{pv['source_tree_sha256']}` ({pv.get('source_file_count', '?')} files)" if pv.get("source_tree_sha256") else "—"
            bi = f"`{json.dumps(pv['build_info'], sort_keys=True)}`" if pv.get("build_info") is not None else "—"
            L.append(f"| **{arm_lbl}** | `{pv.get('fso_path') or '—'}` | {commit} | {src_sha} | {bi} |")
        L.append("")

        # Compiled .so SHA256 table
        so_rows = []
        for arm, arm_lbl in (("030", "0.3.0"), ("v2", "V2")):
            so_map = prov_by_arm[arm].get("so_sha256") or {}
            for rel, sha in sorted(so_map.items()):
                so_rows.append((arm_lbl, rel, sha))
        if so_rows:
            L.append("| Arm | Compiled Binary (`.so*`) | SHA256 |")
            L.append("|:---:|:---|:---|")
            for arm_lbl, rel, sha in so_rows:
                L.append(f"| **{arm_lbl}** | `{rel}` | `{sha}` |")
            L.append("")

        # Exact step commands from manifest
        runs = man.get("runs") or []
        cmds_present = [r for r in runs if r.get("cmd")]
        if cmds_present:
            L.append(f"<details><summary>Exact step command lines ({len(cmds_present)} runs)</summary>\n")
            for r in cmds_present:
                L.append(f"- `[{r.get('arm')}] {r.get('step')}` (rc={r.get('rc')}, {r.get('elapsed_s')}s): `{r['cmd']}`")
            L.append("\n</details>\n")
    return L


def generate_report(results_root: str, cards_filter: list[str] | None = None) -> str:
    active_cards = [c for c in CARDS if not cards_filter or c[0] in cards_filter]
    all_data = {card: _load_card_data(results_root, card, sm) for card, _, sm in active_cards}

    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    present_labels = [lbl for card, lbl, _ in active_cards if all_data[card]["exists"]]

    # Render detailed sections FIRST so cd["audit"] is 100% populated before rendering
    # the top-of-report Executive Summary Matrix and Pointwise Regression Audit!
    sec_1 = _render_section_dense_gemm(all_data, active_cards)
    sec_2 = _render_section_mlp_fwd(all_data, active_cards)
    sec_3 = _render_section_issue12(all_data, active_cards)
    sec_4 = _render_section_moe(all_data, active_cards)
    sec_5 = _render_section_attention(all_data)
    sec_6 = _render_section_quant(all_data, active_cards)
    sec_7 = _render_section_cupti(all_data, active_cards)
    sec_8 = _render_section_parity(all_data, active_cards)
    sec_9 = _render_section_provenance(all_data, active_cards)

    L = [
        "# fish-scales-ops V2 vs 0.3.0 — Pointwise Head-to-Head Operator A/B Report",
        "",
        f"- **Generated (UTC)**: `{ts}`",
        f"- **Results Root**: `{os.path.abspath(results_root)}`",
        f"- **Cards Present**: {', '.join(present_labels) if present_labels else '*(none found)*'}",
        "- **Acceptance Contract**: `docs/perf/V2_POINTWISE_CONTRACT.md` — strict pointwise `V2 <= 0.3.0` on EVERY cell (`TIE` within `+2%` with overlapping ABBA CI95 ONLY IF `acceptance_roofline_pct >= 90%`).",
        "- **Roofline Rules**: Memory-bound uses `85% <= mbu_copy_floor_pct <= 100%` (any `> 100%` or `l2_hot` is physically invalid -> `FAIL`); Compute-bound uses nominal datasheet `mfu_boost_pct >= 75%` OR same-session `ref_best_pct >= 95%` (**NEVER `mfu_live_pct`** — `mfu_live_pct` and `live_sm_mhz` are strictly diagnostic telemetry); Launch-bound uses `us <= empty_graph_floor_us + 1.0`.",
        "",
    ]

    L.extend(_render_executive_summary(all_data, active_cards))
    L.extend(_render_pointwise_regression_audit(all_data, active_cards))
    L.extend(_render_abba_section(all_data, active_cards))
    L.extend(sec_1)
    L.extend(sec_2)
    L.extend(sec_3)
    L.extend(sec_4)
    L.extend(sec_5)
    L.extend(sec_6)
    L.extend(sec_7)
    L.extend(sec_8)
    L.extend(sec_9)
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True, help="Root dir containing h200/, b300/, 5090/ subdirs")
    ap.add_argument("--out", default="-", help="Output Markdown path or - for stdout")
    ap.add_argument("--cards", default=None, help="Optional comma-separated card filter (e.g. h200,b300,5090)")
    args = ap.parse_args()

    cards_filter = [c.strip() for c in args.cards.split(",") if c.strip()] if args.cards else None
    md = generate_report(args.results_root, cards_filter=cards_filter)

    if args.out == "-":
        sys.stdout.write(md)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"Wrote pointwise A/B Markdown report to {args.out}")


if __name__ == "__main__":
    main()
