#!/usr/bin/env python3
"""Comprehensive A/B Markdown Report Generator: FSO 0.3.0 vs FSO V2.

Reads `<results_root>/{h200,b300,5090}/` (`parity.json`, `030/*.jsonl`,
`v2/*.jsonl`, `030/cupti_*.json`, `v2/cupti_*.json`) and emits a structured
Markdown report organized **BY OPERATOR FIRST, THEN BY GPU CARD (H200 / B300 /
RTX 5090) UNDER EACH OPERATOR**.

Gracefully handles missing cards, partial runs, or failed cells without crashing.
Standard library only (no torch/CUDA dependency).

Usage:
    python3 bench/generate_v1_ab_report.py \
        --results-root /tmp/fso_v1_ab \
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
        return t030 / tv2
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
    matches = sorted(glob.glob(os.path.join(arm_dir, "cupti_*.json")))
    for m in matches:
        data = _load_json(m)
        if data is not None:
            return data
    return None


def _card_dirs(root: str, card: str) -> tuple[str, str, str]:
    cdir = os.path.join(root, card)
    return cdir, os.path.join(cdir, "030"), os.path.join(cdir, "v2")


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
        "parity": _load_json(os.path.join(cdir, "parity.json")),
        "dense": {},
        "mlp": {},
        "issue12": {},
        "moe": {},
        "quant": {},
        "attn": {},
        "cupti": {},
    }
    if not data["exists"]:
        return data

    for arm, adir in (("030", d030), ("v2", dv2)):
        # Dense families
        data["dense"][arm] = {
            "qwen3-4b": _load_jsonl(os.path.join(adir, f"gemm_sm{sm}_qwen3_4b.jsonl")),
            "qwen3-30a3": _load_jsonl(os.path.join(adir, f"gemm_sm{sm}_qwen3_30a3_dense.jsonl")),
            "qwen3.5-35a3": _load_jsonl(os.path.join(adir, f"gemm_sm{sm}_qwen3_35a3_dense.jsonl")),
        }
        # MLP fwd
        data["mlp"][arm] = _load_jsonl(os.path.join(adir, f"gemm_sm{sm}_qwen3_4b_mlp_fwd.jsonl"))
        # Issue #12 roles
        data["issue12"][arm] = _load_jsonl(os.path.join(adir, f"issue12_roles_{card}.jsonl"))
        # MoE 9 suites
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
        # Quant
        data["quant"][arm] = _load_jsonl(os.path.join(adir, f"quant_{card}.jsonl"))
        # Attention (5090)
        if card == "5090":
            data["attn"][arm] = {
                "causal_decode": _load_jsonl(os.path.join(adir, "attn_qwen3_llama3_causal_decode_5090.jsonl")),
                "noncausal": _load_jsonl(os.path.join(adir, "attn_qwen3_llama3_noncausal_5090.jsonl")),
                "extend": _load_jsonl(os.path.join(adir, "attn_extend_paged_5090.jsonl")),
                "decode_table": _load_jsonl(os.path.join(adir, "attn_decode_table_5090.jsonl")),
            }
        # CUPTI
        data["cupti"][arm] = _find_cupti_json(adir, card)

    return data


# ---------------------------------------------------------------------------
# Summary statistics extractors for Executive Matrix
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


def _dense_gemm_ratios(cd: dict, prec: str) -> tuple[list[float], list[float], list[float]]:
    all_r, dec_r, pre_r = [], [], []
    if not cd["exists"] or (prec == "mxfp8" and cd["card"] == "h200"):
        return all_r, dec_r, pre_r
    for fam in ("qwen3-4b", "qwen3-30a3", "qwen3.5-35a3"):
        _, r0 = cd["dense"]["030"][fam]
        _, r2 = cd["dense"]["v2"][fam]
        m0 = {(x.get("tag"), x.get("M"), x.get("N"), x.get("K")): x for x in r0 if "M" in x}
        for x2 in r2:
            if "M" not in x2:
                continue
            k = (x2.get("tag"), x2.get("M"), x2.get("N"), x2.get("K"))
            x0 = m0.get(k)
            if not x0:
                continue
            t0 = (x0.get(prec) or {}).get("us") if isinstance(x0.get(prec), dict) else None
            t2 = (x2.get(prec) or {}).get("us") if isinstance(x2.get(prec), dict) else None
            sp = _spd(t0, t2)
            if sp is not None:
                all_r.append(sp)
                m = int(x2["M"])
                if x2.get("tag") != "cubic":
                    if m <= 64:
                        dec_r.append(sp)
                    elif m >= 256:
                        pre_r.append(sp)
    return all_r, dec_r, pre_r


def _mlp_fwd_ratios(cd: dict, prec: str) -> tuple[list[float], list[float], list[float]]:
    all_r, dec_r, pre_r = [], [], []
    if not cd["exists"] or (prec == "mxfp8" and cd["card"] == "h200"):
        return all_r, dec_r, pre_r
    _, r0 = cd["mlp"]["030"]
    _, r2 = cd["mlp"]["v2"]
    m0 = {x.get("M"): x for x in r0 if "M" in x}
    for x2 in r2:
        m = x2.get("M")
        x0 = m0.get(m)
        if not x0:
            continue
        t0 = (x0.get(prec) or {}).get("graph_us") if isinstance(x0.get(prec), dict) else None
        t2 = (x2.get(prec) or {}).get("graph_us") if isinstance(x2.get(prec), dict) else None
        sp = _spd(t0, t2)
        if sp is not None:
            all_r.append(sp)
            if int(m) <= 64:
                dec_r.append(sp)
            elif int(m) >= 256:
                pre_r.append(sp)
    return all_r, dec_r, pre_r


def _issue12_ratios(cd: dict) -> tuple[list[float], list[float], list[float]]:
    all_r, dec_r, pre_r = [], [], []
    if not cd["exists"]:
        return all_r, dec_r, pre_r
    _, r0 = cd["issue12"]["030"]
    _, r2 = cd["issue12"]["v2"]
    i0 = _index_issue12_roles(r0)
    i2 = _index_issue12_roles(r2)
    for (role, m), row2 in i2.items():
        row0 = i0.get((role, m))
        if not row0:
            continue
        sp = _spd(_arm_us(row0, "fso_epi"), _arm_us(row2, "fso_epi"))
        if sp is None:
            sp = _spd(_arm_us(row0, "fso_today"), _arm_us(row2, "fso_today"))
        if sp is not None:
            all_r.append(sp)
            if m <= 64:
                dec_r.append(sp)
            elif m >= 256:
                pre_r.append(sp)
    return all_r, dec_r, pre_r


def _moe_ratios(cd: dict) -> tuple[list[float], list[float], list[float]]:
    all_r, dec_r, pre_r = [], [], []
    if not cd["exists"]:
        return all_r, dec_r, pre_r
    for suite in cd["moe"]["030"]:
        _, r0 = cd["moe"]["030"][suite]
        _, r2 = cd["moe"]["v2"][suite]
        m0 = {(x.get("impl"), x.get("proj"), x.get("M"), x.get("live")): x for x in r0 if "us" in x}
        for x2 in r2:
            if "us" not in x2:
                continue
            k = (x2.get("impl"), x2.get("proj"), x2.get("M"), x2.get("live"))
            x0 = m0.get(k)
            if not x0:
                continue
            sp = _spd(x0.get("us"), x2.get("us"))
            if sp is not None:
                all_r.append(sp)
                m_eff = int(x2["live"]) if x2.get("live") is not None else int(x2["M"])
                if m_eff <= 64:
                    dec_r.append(sp)
                elif m_eff >= 256:
                    pre_r.append(sp)
    return all_r, dec_r, pre_r


def _attn_ratios(cd: dict) -> tuple[list[float], list[float], list[float]]:
    all_r, dec_r, pre_r = [], [], []
    if not cd["exists"] or cd["card"] != "5090":
        return all_r, dec_r, pre_r
    # Contiguous prefill + decode
    for key in ("causal_decode", "noncausal"):
        _, r0 = cd["attn"]["030"][key]
        _, r2 = cd["attn"]["v2"][key]
        m0 = {(x.get("mode"), x.get("model"), x.get("B"), x.get("S") or x.get("KV"), x.get("causal")): x for x in r0}
        for x2 in r2:
            k = (x2.get("mode"), x2.get("model"), x2.get("B"), x2.get("S") or x2.get("KV"), x2.get("causal"))
            x0 = m0.get(k)
            if not x0:
                continue
            sp = _spd(x0.get("mxfp8_us"), x2.get("mxfp8_us"))
            if sp is not None:
                all_r.append(sp)
                if x2.get("mode") == "decode":
                    dec_r.append(sp)
                else:
                    pre_r.append(sp)
    # Decode table 5090
    _, d0 = cd["attn"]["030"]["decode_table"]
    _, d2 = cd["attn"]["v2"]["decode_table"]
    dm0 = {(x.get("model"), x.get("B"), x.get("S")): x for x in d0 if "graph_us" in x}
    for x2 in d2:
        if "graph_us" not in x2:
            continue
        x0 = dm0.get((x2.get("model"), x2.get("B"), x2.get("S")))
        if not x0:
            continue
        sp = _spd(x0.get("graph_us"), x2.get("graph_us"))
        if sp is not None:
            all_r.append(sp)
            dec_r.append(sp)
    # Extend paged
    _, e0 = cd["attn"]["030"]["extend"]
    _, e2 = cd["attn"]["v2"]["extend"]
    em0 = {x.get("shape"): x for x in e0 if "t_fso_us" in x}
    for x2 in e2:
        if "t_fso_us" not in x2:
            continue
        x0 = em0.get(x2.get("shape"))
        if not x0:
            continue
        sp = _spd(x0.get("t_fso_us"), x2.get("t_fso_us"))
        if sp is not None:
            all_r.append(sp)
            if x2.get("mode") == "decode":
                dec_r.append(sp)
            else:
                pre_r.append(sp)
    return all_r, dec_r, pre_r


def _quant_ratios(cd: dict) -> tuple[list[float], list[float], list[float]]:
    all_r, dec_r, pre_r = [], [], []
    if not cd["exists"]:
        return all_r, dec_r, pre_r
    _, r0 = cd["quant"]["030"]
    _, r2 = cd["quant"]["v2"]
    m0 = {(x.get("op"), x.get("M"), x.get("K")): x for x in r0 if "us" in x}
    for x2 in r2:
        if "us" not in x2:
            continue
        x0 = m0.get((x2.get("op"), x2.get("M"), x2.get("K")))
        if not x0:
            continue
        sp = _spd(x0.get("us"), x2.get("us"))
        if sp is not None:
            all_r.append(sp)
            m = int(x2["M"])
            if m <= 64:
                dec_r.append(sp)
            elif m >= 256:
                pre_r.append(sp)
    return all_r, dec_r, pre_r


def _cupti_ratios(cd: dict) -> tuple[list[float], list[float], list[float]]:
    all_r, dec_r, pre_r = [], [], []
    c0, c2 = cd["cupti"].get("030"), cd["cupti"].get("v2")
    if not c0 or not c2:
        return all_r, dec_r, pre_r
    t0 = {(x.get("M"), x.get("mode"), x.get("pdl_mode")): x for x in c0.get("audio_tower_32l", []) if "graph_us" in x}
    for x2 in c2.get("audio_tower_32l", []):
        if x2.get("pdl_mode") != "pdl_on" or "graph_us" not in x2:
            continue
        x0 = t0.get((x2.get("M"), x2.get("mode"), "pdl_on"))
        sp = _spd(x0.get("graph_us") if x0 else None, x2.get("graph_us"))
        if sp is not None:
            all_r.append(sp)
            if int(x2["M"]) >= 256:
                pre_r.append(sp)
    q0 = {(x.get("case_id"), x.get("pdl_mode")): x for x in c0.get("qwen35_35a3_40l", []) if "graph_us" in x}
    for x2 in c2.get("qwen35_35a3_40l", []):
        if x2.get("pdl_mode") != "pdl_on" or "graph_us" not in x2:
            continue
        x0 = q0.get((x2.get("case_id"), "pdl_on"))
        sp = _spd(x0.get("graph_us") if x0 else None, x2.get("graph_us"))
        if sp is not None:
            all_r.append(sp)
            eff = int(x2["live"]) if x2.get("live") is not None else int(x2["M"])
            if eff <= 64:
                dec_r.append(sp)
            elif eff >= 256:
                pre_r.append(sp)
    return all_r, dec_r, pre_r


def _count_card_errors(cd: dict) -> dict[str, dict[str, Any]]:
    """Count measured, errored, and n/a cells across all steps per arm."""
    out: dict[str, dict[str, Any]] = {}
    if not cd["exists"]:
        return out
    for arm in ("030", "v2"):
        ok_n, err_n, na_n = 0, 0, 0
        samples: list[str] = []

        def inspect_row(step: str, r: dict):
            nonlocal ok_n, err_n, na_n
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
        out[arm] = {"ok": ok_n, "errors": err_n, "na": na_n, "samples": samples}
    return out


# ---------------------------------------------------------------------------
# Report section renderers
# ---------------------------------------------------------------------------
def _render_executive_summary(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## Executive Summary Matrix (Operator × GPU Card)", ""]
    L.append("Speedup = `T(0.3.0) / T(V2)` (`> 1.00×` = V2 faster). Decode = `M <= 64` (or decode attention); Prefill = `M >= 256` (or prefill/extend attention).")
    L.append("")

    ops = [
        ("1a. Dense GEMM — MXFP8 (Blackwell)", ("dense_gemm",), ("linear_mxfp8",), lambda cd: _dense_gemm_ratios(cd, "mxfp8")),
        ("1b. Dense GEMM — BSFP8 (All Cards)", ("dense_gemm",), ("linear_fp8_bsfp8",), lambda cd: _dense_gemm_ratios(cd, "bsfp8")),
        ("2a. Dense MLP Forward — MXFP8 (Blackwell)", ("dense_mlp",), ("mlp_fwd_mxfp8",), lambda cd: _mlp_fwd_ratios(cd, "mxfp8")),
        ("2b. Dense MLP Forward — BSFP8 (All Cards)", ("dense_mlp",), ("mlp_fwd_bsfp8",), lambda cd: _mlp_fwd_ratios(cd, "bsfp8")),
        ("3. Dense API & Epilogues (Issue #12)", ("dense_api",), None, _issue12_ratios),
        ("4. MoE Grouped GEMM & Layer (30A3/35A3)", ("moe_layer", "moe_grouped"), None, _moe_ratios),
        ("5. MXFP8 Flash Attention (sm_120)", ("attention",), None, _attn_ratios),
        ("6. Quantization & MoE Router TopK", ("quant",), None, _quant_ratios),
        ("7. Composite Chains (CUPTI PDL-On Graph)", None, None, _cupti_ratios),
    ]

    hdr = ["Operator"]
    sep = [":---"]
    for _, label, _ in active_cards:
        hdr += [f"{label} Parity", f"{label} Geomean", f"{label} Decode", f"{label} Prefill"]
        sep += [":---:", "---:", "---:", "---:"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("| " + " | ".join(sep) + " |")

    for op_label, par_fams, par_ops, ratio_fn in ops:
        row = [op_label]
        for card, _, _ in active_cards:
            cd = all_data[card]
            is_na_card = (
                not cd["exists"]
                or (op_label.startswith("5.") and card != "5090")
                or ("Blackwell" in op_label and card == "h200")
            )
            if is_na_card:
                row += ["—", "—", "—", "—"]
                continue
            par = _parity_summary(cd, par_fams, par_ops)
            all_r, dec_r, pre_r = ratio_fn(cd)
            row += [par, _fmt_spd(_geomean(all_r)), _fmt_spd(_geomean(dec_r)), _fmt_spd(_geomean(pre_r))]
        L.append("| " + " | ".join(row) + " |")
    L.append("")

    # Brief failed/errored-cell summary per card
    L.append("### Cell Health Summary (Measured / Errored / n/a Cells)")
    L.append("")
    L.append("| Card | 0.3.0 Measured | 0.3.0 Errored | 0.3.0 n/a | V2 Measured | V2 Errored | V2 n/a |")
    L.append("|:---|---:|---:|---:|---:|---:|---:|")
    err_notes: list[str] = []
    for card, label, _ in active_cards:
        cd = all_data[card]
        if not cd["exists"]:
            L.append(f"| {label} | — | — | — | — | — | — |")
            continue
        hc = _count_card_errors(cd)
        h0, h2 = hc["030"], hc["v2"]
        L.append(f"| {label} | {h0['ok']} | {h0['errors']} | {h0['na']} | {h2['ok']} | {h2['errors']} | {h2['na']} |")
        for arm_lbl, h in (("0.3.0", h0), ("V2", h2)):
            for s in h["samples"]:
                err_notes.append(f"- `{label}` ({arm_lbl}): `{s}`")
    L.append("")
    if err_notes:
        L.append("**Errored Cell Samples:**")
        L.extend(err_notes[:12])
        L.append("")
    return L


def _render_key_workload_rollup(all_data: dict[str, dict]) -> list[str]:
    L = ["## Key Workload Rollup Table", ""]

    # 1. 32L Audio Tower on B300 (M=78, 533, 1079)
    L.append("### A. 32-Layer Audio Tower Composite — B300 (`M = 78, 533, 1079`)")
    L.append("")
    cd_b300 = all_data.get("b300")
    if cd_b300 and cd_b300["exists"]:
        _, r0 = cd_b300["issue12"]["030"]
        _, r2 = cd_b300["issue12"]["v2"]
        i0 = _index_issue12_roles(r0)
        i2 = _index_issue12_roles(r2)
        c0 = cd_b300["cupti"].get("030")
        c2 = cd_b300["cupti"].get("v2")
        ct0 = {(x.get("M"), x.get("mode")): x for x in (c0.get("audio_tower_32l", []) if c0 else []) if x.get("pdl_mode") == "pdl_on"}
        ct2 = {(x.get("M"), x.get("mode")): x for x in (c2.get("audio_tower_32l", []) if c2 else []) if x.get("pdl_mode") == "pdl_on"}

        L.append("| M | Composite Mode | Issue #12 0.3.0 (ms) | Issue #12 V2 (ms) | Issue #12 Speedup | 32L Graph 0.3.0 (ms) | 32L Graph V2 (ms) | 32L Graph Speedup |")
        L.append("|---:|:---|---:|---:|---:|---:|---:|---:|")
        for M in (78, 533, 1079):
            comp0 = _compute_tower_composites(i0, M)
            comp2 = _compute_tower_composites(i2, M)
            for mode in ("bf16", "fso_today", "fso_epi", "fso_best_fsoquant", "fso_best_producerquant"):
                u0 = comp0.get(mode)
                u2 = comp2.get(mode)
                m0_ms = u0 / 1000.0 if u0 is not None else None
                m2_ms = u2 / 1000.0 if u2 is not None else None
                g0_ms = ct0.get((M, mode), {}).get("graph_ms")
                g2_ms = ct2.get((M, mode), {}).get("graph_ms")
                L.append(
                    f"| {M} | `{mode}` | {_fmt_f(m0_ms, 3)} | {_fmt_f(m2_ms, 3)} | {_fmt_spd(_spd(m0_ms, m2_ms))} | "
                    f"{_fmt_f(g0_ms, 3)} | {_fmt_f(g2_ms, 3)} | {_fmt_spd(_spd(g0_ms, g2_ms))} |"
                )
        L.append("")
    else:
        L.append("*(B300 results not present)*\n")

    # 2. Qwen3.5-35B-A3B 40L on B300 (M=1, 256, 4096, padded 256/1)
    L.append("### B. Qwen3.5-35B-A3B 40-Layer Operator Chain — B300 (`M = 1, 256, 4096, padded (256, 1)`)")
    L.append("")
    if cd_b300 and cd_b300["exists"]:
        c0 = cd_b300["cupti"].get("030")
        c2 = cd_b300["cupti"].get("v2")
        q0 = {x.get("case_id"): x for x in (c0.get("qwen35_35a3_40l", []) if c0 else []) if x.get("pdl_mode") == "pdl_on"}
        q2 = {x.get("case_id"): x for x in (c2.get("qwen35_35a3_40l", []) if c2 else []) if x.get("pdl_mode") == "pdl_on"}

        # Also build analytic 40-layer rollup from standalone Dense C + MoE 35A3 JSONLs
        _, d0_rows = cd_b300["dense"]["030"]["qwen3.5-35a3"]
        _, d2_rows = cd_b300["dense"]["v2"]["qwen3.5-35a3"]
        d0_map = {
            (x.get("tag"), x.get("M")): (x.get("mxfp8") or {}).get("us")
            for x in d0_rows if "M" in x and isinstance(x.get("mxfp8"), dict)
        }
        d2_map = {
            (x.get("tag"), x.get("M")): (x.get("mxfp8") or {}).get("us")
            for x in d2_rows if "M" in x and isinstance(x.get("mxfp8"), dict)
        }
        _, m0_sh = cd_b300["moe"]["030"]["35a3_shared"]
        _, m2_sh = cd_b300["moe"]["v2"]["35a3_shared"]
        sh0 = {x.get("M"): x.get("us") for x in m0_sh if "us" in x}
        sh2 = {x.get("M"): x.get("us") for x in m2_sh if "us" in x}
        _, m0_pad = cd_b300["moe"]["030"]["35a3_padded"]
        _, m2_pad = cd_b300["moe"]["v2"]["35a3_padded"]
        pad0 = {(x.get("M"), x.get("live")): x.get("us") for x in m0_pad if "us" in x}
        pad2 = {(x.get("M"), x.get("live")): x.get("us") for x in m2_pad if "us" in x}

        def analytic_40l_ms(dmap, shmap, padmap, cid: str, M: int, live: int | None) -> float | None:
            parts = [
                (10, dmap.get(("wqkv_gated", M))),
                (10, dmap.get(("wo", M))),
                (30, dmap.get(("gdn_in_proj", M))),
                (30, dmap.get(("gdn_out_proj", M))),
            ]
            if live is not None:
                parts += [
                    (40, padmap.get((M, live))),
                    (40, dmap.get(("shared_gate_up", M))),
                    (40, dmap.get(("shared_down", M))),
                ]
            else:
                parts.append((40, shmap.get(M)))
            if any(v is None for _, v in parts):
                return None
            return sum(c * v for c, v in parts) / 1000.0  # type: ignore[operator]

        L.append("| Workload Point | Measured 40L 0.3.0 (ms) | Measured 40L V2 (ms) | 40L Speedup | Per-Layer V2 (µs) | Analytic 40L 0.3.0 (ms) | Analytic 40L V2 (ms) | Analytic Speedup |")
        L.append("|:---|---:|---:|---:|---:|---:|---:|---:|")
        for cid, M, live in [("M1", 1, None), ("M256", 256, None), ("M4096", 4096, None), ("padded_256_1", 256, 1)]:
            g0 = q0.get(cid, {}).get("graph_ms")
            g2 = q2.get(cid, {}).get("graph_ms")
            pl2 = q2.get(cid, {}).get("per_layer_us")
            a0 = analytic_40l_ms(d0_map, sh0, pad0, cid, M, live)
            a2 = analytic_40l_ms(d2_map, sh2, pad2, cid, M, live)
            L.append(
                f"| `{cid}` | {_fmt_f(g0, 3)} | {_fmt_f(g2, 3)} | {_fmt_spd(_spd(g0, g2))} | "
                f"{_fmt_f(pl2, 1)} | {_fmt_f(a0, 3)} | {_fmt_f(a2, 3)} | {_fmt_spd(_spd(a0, a2))} |"
            )
        L.append("")
    else:
        L.append("*(B300 results not present)*\n")

    # 3. RTX 5090 Decode Attention (CUDA Graph + Eager)
    L.append("### C. RTX 5090 Decode Attention — CUDA Graph `(4,1024), (1,512), (16,2048)` & Eager `(4,1024)`")
    L.append("")
    cd_5090 = all_data.get("5090")
    if cd_5090 and cd_5090["exists"]:
        _, d0 = cd_5090["attn"]["030"]["decode_table"]
        _, d2 = cd_5090["attn"]["v2"]["decode_table"]
        m0 = {(x.get("model"), x.get("B"), x.get("S")): x for x in d0 if "graph_us" in x}
        m2 = {(x.get("model"), x.get("B"), x.get("S")): x for x in d2 if "graph_us" in x}
        if m0 or m2:
            L.append("| Model (Hq/Hkv/D) | (B, S) | Graph 0.3.0 (µs) | Graph V2 (µs) | Graph Speedup | Eager 0.3.0 (µs) | Eager V2 (µs) | Eager Speedup | V2 KV GB/s | V2 cos |")
            L.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            keys = sorted(set(m0) | set(m2), key=lambda k: ((0 if (k[1], k[2]) == (4, 1024) else 1 if (k[1], k[2]) == (1, 512) else 2 if (k[1], k[2]) == (16, 2048) else 3), k[0]))
            for k in keys:
                r0, r2 = m0.get(k, {}), m2.get(k, {})
                ref = r2 or r0
                cfg = f"{ref.get('model')} ({ref.get('H_q')}/{ref.get('H_kv')}/{ref.get('D')})"
                L.append(
                    f"| {cfg} | ({k[1]}, {k[2]}) | {_fmt_f(r0.get('graph_us'))} | {_fmt_f(r2.get('graph_us'))} | "
                    f"{_fmt_spd(_spd(r0.get('graph_us'), r2.get('graph_us')))} | "
                    f"{_fmt_f(r0.get('eager_us'))} | {_fmt_f(r2.get('eager_us'))} | "
                    f"{_fmt_spd(_spd(r0.get('eager_us'), r2.get('eager_us')))} | "
                    f"{_fmt_f(r2.get('kv_gbps_graph'), 1)} | {_fmt_f(r2.get('cos'), 4)} |"
                )
            L.append("")
        else:
            L.append("*(RTX 5090 decode table results not present)*\n")
    else:
        L.append("*(RTX 5090 results not present)*\n")

    # 4. RTX 5090 LLM Linear (M = 1..32)
    L.append("### D. RTX 5090 LLM Linear (`M = 1..32`, TP2 `qkv_tp2` & `o_tp2`)")
    L.append("")
    if cd_5090 and cd_5090["exists"]:
        _, r0 = cd_5090["issue12"]["030"]
        _, r2 = cd_5090["issue12"]["v2"]
        i0 = _index_issue12_roles(r0)
        i2 = _index_issue12_roles(r2)
        decode_ms = [1, 2, 4, 8, 12, 16, 20, 24, 32]
        rows_found = [m for m in decode_ms if any((role, m) in i2 or (role, m) in i0 for role in ("qkv_tp2", "o_tp2"))]
        if rows_found:
            L.append("| M | `qkv_tp2` 0.3.0 (µs) | `qkv_tp2` V2 (µs) | Speedup | `o_tp2` 0.3.0 (µs) | `o_tp2` V2 (µs) | Speedup | 48L `fso_today` 0.3.0 (ms) | 48L `fso_today` V2 (ms) | 48L Speedup |")
            L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for m in rows_found:
                q0 = _arm_us(i0.get(("qkv_tp2", m)), "fso_today")
                q2 = _arm_us(i2.get(("qkv_tp2", m)), "fso_today")
                o0 = _arm_us(i0.get(("o_tp2", m)), "fso_today")
                o2 = _arm_us(i2.get(("o_tp2", m)), "fso_today")
                c0 = _compute_llm_composites(i0, m, "qkv_tp2", "o_tp2")["fso_today"]
                c2 = _compute_llm_composites(i2, m, "qkv_tp2", "o_tp2")["fso_today"]
                c0_ms = c0 / 1000.0 if c0 is not None else None
                c2_ms = c2 / 1000.0 if c2 is not None else None
                L.append(
                    f"| {m} | {_fmt_f(q0)} | {_fmt_f(q2)} | {_fmt_spd(_spd(q0, q2))} | "
                    f"{_fmt_f(o0)} | {_fmt_f(o2)} | {_fmt_spd(_spd(o0, o2))} | "
                    f"{_fmt_f(c0_ms, 3)} | {_fmt_f(c2_ms, 3)} | {_fmt_spd(_spd(c0_ms, c2_ms))} |"
                )
            L.append("")
        else:
            L.append("*(RTX 5090 Issue #12 LLM linear results not present)*\n")
    else:
        L.append("*(RTX 5090 results not present)*\n")

    return L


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
            # Summary per (tag, precision)
            L.append("| Projection | Precision | All Geomean | Decode (`M<=64`) | Prefill (`M>=256`) | Peak V2 TF | Min V2 cos |")
            L.append("|:---|:---:|---:|---:|---:|---:|---:|")
            for tag in tags:
                for prec in precs:
                    all_sp, dec_sp, pre_sp, tfs, coss = [], [], [], [], []
                    keys = sorted([k for k in (set(m0) | set(m2)) if k[0] == tag], key=lambda k: k[1])
                    for k in keys:
                        x0, x2 = m0.get(k, {}), m2.get(k, {})
                        u0 = x0.get(prec, {}).get("us") if isinstance(x0.get(prec), dict) else None
                        u2 = x2.get(prec, {}).get("us") if isinstance(x2.get(prec), dict) else None
                        sp = _spd(u0, u2)
                        if sp is not None:
                            all_sp.append(sp)
                            if tag != "cubic":
                                if k[1] <= 64:
                                    dec_sp.append(sp)
                                elif k[1] >= 256:
                                    pre_sp.append(sp)
                        if isinstance(u2, (int, float)) and u2 > 0:
                            tfs.append(2.0 * k[1] * k[2] * k[3] / (u2 * 1e6))
                        c2 = x2.get(prec, {}).get("cos") if isinstance(x2.get(prec), dict) else None
                        if isinstance(c2, (int, float)):
                            coss.append(c2)
                    if all_sp or tfs:
                        L.append(
                            f"| `{tag}` | `{prec}` | {_fmt_spd(_geomean(all_sp))} | {_fmt_spd(_geomean(dec_sp))} | "
                            f"{_fmt_spd(_geomean(pre_sp))} | {_fmt_f(max(tfs) if tfs else None, 1)} | "
                            f"{_fmt_f(min(coss) if coss else None, 4)} |"
                        )
            L.append("")

            # Detailed key-M rows (1, 16, 64, 256, 1024, 4096, 8192 + all cubic sizes)
            key_ms = {1, 8, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192}
            primary_prec = precs[0]
            L.append(f"<details><summary>Detailed `{fam}` (`{primary_prec}`) per-M table</summary>\n")
            L.append(f"| Tag | M | N | K | BF16 µs | 0.3.0 {primary_prec} µs | V2 {primary_prec} µs | Speedup | V2 TF | V2 cos |")
            L.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for tag in tags:
                keys = sorted([k for k in (set(m0) | set(m2)) if k[0] == tag], key=lambda k: k[1])
                for k in keys:
                    if tag != "cubic" and k[1] not in key_ms:
                        continue
                    x0, x2 = m0.get(k, {}), m2.get(k, {})
                    bf = (x2.get("bf16") or x0.get("bf16") or {}).get("us")
                    u0 = x0.get(primary_prec, {}).get("us") if isinstance(x0.get(primary_prec), dict) else None
                    u2 = x2.get(primary_prec, {}).get("us") if isinstance(x2.get(primary_prec), dict) else None
                    c2 = x2.get(primary_prec, {}).get("cos") if isinstance(x2.get(primary_prec), dict) else None
                    tf2 = (2.0 * k[1] * k[2] * k[3] / (u2 * 1e6)) if isinstance(u2, (int, float)) and u2 > 0 else None
                    L.append(
                        f"| `{tag}` | {k[1]} | {k[2]} | {k[3]} | {_fmt_f(bf)} | {_fmt_f(u0)} | {_fmt_f(u2)} | "
                        f"{_fmt_spd(_spd(u0, u2))} | {_fmt_f(tf2, 1)} | {_fmt_f(c2, 4)} |"
                    )
            L.append("\n</details>\n")
        if not any_rows:
            L.append("*(no dense GEMM JSONL files found)*\n")
    return L


def _render_section_mlp_fwd(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## 2. Dense MLP Forward Block (Qwen3-4B SwiGLU BSFP8 & MXFP8)", ""]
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
        has_mx = card != "h200"
        if has_mx:
            L.append("| M | BF16 µs | BSFP8 0.3.0 µs | BSFP8 V2 µs | BSFP8 Speedup | MXFP8 0.3.0 µs | MXFP8 V2 µs | MXFP8 Speedup | MXFP8 V2 cos |")
            L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        else:
            L.append("| M | BF16 µs | BSFP8 0.3.0 µs | BSFP8 V2 µs | BSFP8 Speedup | BSFP8 V2 cos |")
            L.append("|---:|---:|---:|---:|---:|---:|")
        bs_spds, mx_spds = [], []
        for m in sorted(set(m0) | set(m2)):
            x0, x2 = m0.get(m, {}), m2.get(m, {})
            bf = (x2.get("bf16") or x0.get("bf16") or {}).get("graph_us")
            b0 = x0.get("bsfp8", {}).get("graph_us") if isinstance(x0.get("bsfp8"), dict) else None
            b2 = x2.get("bsfp8", {}).get("graph_us") if isinstance(x2.get("bsfp8"), dict) else None
            bc2 = x2.get("bsfp8", {}).get("cos") if isinstance(x2.get("bsfp8"), dict) else None
            bsp = _spd(b0, b2)
            if bsp:
                bs_spds.append(bsp)
            if has_mx:
                u0 = x0.get("mxfp8", {}).get("graph_us") if isinstance(x0.get("mxfp8"), dict) else None
                u2 = x2.get("mxfp8", {}).get("graph_us") if isinstance(x2.get("mxfp8"), dict) else None
                mc2 = x2.get("mxfp8", {}).get("cos") if isinstance(x2.get("mxfp8"), dict) else None
                msp = _spd(u0, u2)
                if msp:
                    mx_spds.append(msp)
                L.append(
                    f"| {m} | {_fmt_f(bf)} | {_fmt_f(b0)} | {_fmt_f(b2)} | {_fmt_spd(bsp)} | "
                    f"{_fmt_f(u0)} | {_fmt_f(u2)} | {_fmt_spd(msp)} | {_fmt_f(mc2, 4)} |"
                )
            else:
                L.append(f"| {m} | {_fmt_f(bf)} | {_fmt_f(b0)} | {_fmt_f(b2)} | {_fmt_spd(bsp)} | {_fmt_f(bc2, 4)} |")
        L.append("")
        L.append(f"- **Geomean Speedup**: BSFP8 = {_fmt_spd(_geomean(bs_spds))}" + (f", MXFP8 = {_fmt_spd(_geomean(mx_spds))}" if has_mx else ""))
        L.append("")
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

        # Audio Tower composite across all tower rungs
        tower_ms = sorted({m for (role, m) in (set(i0) | set(i2)) if role == "q"})
        if tower_ms:
            L.append("#### Audio Tower Composite (32L + Head, ms)")
            L.append("")
            L.append("| M | BF16 (ms) | `fso_today` 0.3.0 / V2 (Spd) | `fso_epi` 0.3.0 / V2 (Spd) | `fso_best_fsoquant` 0.3.0 / V2 (Spd) | `fso_best_producerquant` 0.3.0 / V2 (Spd) |")
            L.append("|---:|---:|:---:|:---:|:---:|:---:|")
            for m in tower_ms:
                c0 = _compute_tower_composites(i0, m)
                c2 = _compute_tower_composites(i2, m)
                bf = (c2["bf16"] or c0["bf16"])
                bf_ms = bf / 1000.0 if bf is not None else None

                def pair(k: str) -> str:
                    v0 = c0[k] / 1000.0 if c0[k] is not None else None
                    v2 = c2[k] / 1000.0 if c2[k] is not None else None
                    if v0 is None and v2 is None:
                        return "n/a"
                    return f"{_fmt_f(v0, 3)} / {_fmt_f(v2, 3)} ({_fmt_spd(_spd(v0, v2))})"

                L.append(
                    f"| {m} | {_fmt_f(bf_ms, 3)} | {pair('fso_today')} | {pair('fso_epi')} | "
                    f"{pair('fso_best_fsoquant')} | {pair('fso_best_producerquant')} |"
                )
            L.append("")

        # LLM composite (48L)
        qkv_role = "qkv_tp2" if any(r == "qkv_tp2" for r, _ in (set(i0) | set(i2))) else "qkv"
        o_role = "o_tp2" if qkv_role == "qkv_tp2" else "o"
        llm_ms = sorted({m for (role, m) in (set(i0) | set(i2)) if role == qkv_role})
        if llm_ms:
            L.append(f"#### LLM Dense Composite (48L `{qkv_role}` + `{o_role}`, ms)")
            L.append("")
            key_llm = [m for m in llm_ms if m in {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}]
            L.append("| M | BF16 (ms) | `fso_today` 0.3.0 / V2 (Spd) | `fso_best_fsoquant` 0.3.0 / V2 (Spd) | `fso_best_producerquant` 0.3.0 / V2 (Spd) |")
            L.append("|---:|---:|:---:|:---:|:---:|")
            for m in key_llm:
                c0 = _compute_llm_composites(i0, m, qkv_role, o_role)
                c2 = _compute_llm_composites(i2, m, qkv_role, o_role)
                bf = c2["bf16"] or c0["bf16"]
                bf_ms = bf / 1000.0 if bf is not None else None

                def pair_l(k: str) -> str:
                    v0 = c0[k] / 1000.0 if c0[k] is not None else None
                    v2 = c2[k] / 1000.0 if c2[k] is not None else None
                    if v0 is None and v2 is None:
                        return "n/a"
                    return f"{_fmt_f(v0, 3)} / {_fmt_f(v2, 3)} ({_fmt_spd(_spd(v0, v2))})"

                L.append(f"| {m} | {_fmt_f(bf_ms, 3)} | {pair_l('fso_today')} | {pair_l('fso_best_fsoquant')} | {pair_l('fso_best_producerquant')} |")
            L.append("")

        # Per-role geomean summary
        roles_present = sorted({r for r, _ in (set(i0) | set(i2))})
        L.append("#### Per-Role Geomean Speedup (`0.3.0 / V2`)")
        L.append("")
        L.append("| Role | `fso_today` | `fso_epi` | `fso_epi_2b` | `fso_q_2b` | `fso_quant` |")
        L.append("|:---|---:|---:|---:|---:|---:|")
        for role in roles_present:
            ms_r = sorted({m for r, m in (set(i0) | set(i2)) if r == role})
            cols = [f"`{role}`"]
            for arm in ("fso_today", "fso_epi", "fso_epi_2b", "fso_q_2b", "fso_quant"):
                spds = [sp for m in ms_r if (sp := _spd(_arm_us(i0.get((role, m)), arm), _arm_us(i2.get((role, m)), arm))) is not None]
                cols.append(_fmt_spd(_geomean(spds)))
            L.append("| " + " | ".join(cols) + " |")
        L.append("")
    return L


def _render_section_moe(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## 4. MoE Grouped GEMM & Full MoE Layer (Family B `30A3` & Family C `35A3`)", ""]
    suites = [
        ("30a3_uniform", "Family B (30A3) Uniform"),
        ("35a3_uniform", "Family C (35A3) Uniform"),
        ("35a3_shared", "Family C (35A3) Shared Expert"),
        ("30a3_skew", "Family B (30A3) Skew"),
        ("35a3_skew", "Family C (35A3) Skew"),
        ("30a3_padded", "Family B (30A3) Padded"),
        ("35a3_padded", "Family C (35A3) Padded"),
        ("30a3_ep2", "Family B (30A3) EP=2"),
        ("35a3_ep2", "Family C (35A3) EP=2"),
    ]
    for card, label, _ in active_cards:
        cd = all_data[card]
        L.append(f"### 4.{card.upper()} — {label}")
        L.append("")
        if not cd["exists"]:
            L.append("*(not run / missing)*\n")
            continue

        # Summary table across all 9 suites
        L.append("| Suite | Impl / Proj | Cells | All Geomean | Decode (`M<=64`) | Prefill (`M>=256`) | Peak V2 TF | Min V2 cos |")
        L.append("|:---|:---|---:|---:|---:|---:|---:|---:|")
        any_moe = False
        for skey, slabel in suites:
            _, r0 = cd["moe"]["030"][skey]
            _, r2 = cd["moe"]["v2"][skey]
            if not r0 and not r2:
                continue
            any_moe = True
            groups = sorted({(x.get("impl"), x.get("proj")) for x in (r0 + r2) if "us" in x})
            for impl, proj in groups:
                m0 = {(x.get("M"), x.get("live")): x for x in r0 if x.get("impl") == impl and x.get("proj") == proj and "us" in x}
                m2 = {(x.get("M"), x.get("live")): x for x in r2 if x.get("impl") == impl and x.get("proj") == proj and "us" in x}
                all_sp, dec_sp, pre_sp, tfs, coss = [], [], [], [], []
                for k in sorted(set(m0) | set(m2), key=lambda t: (t[0] or 0, t[1] or 0)):
                    x0, x2 = m0.get(k, {}), m2.get(k, {})
                    sp = _spd(x0.get("us"), x2.get("us"))
                    if sp is not None:
                        all_sp.append(sp)
                        m_eff = int(k[1]) if k[1] is not None else int(k[0])
                        if m_eff <= 64:
                            dec_sp.append(sp)
                        elif m_eff >= 256:
                            pre_sp.append(sp)
                    if isinstance(x2.get("tflops"), (int, float)):
                        tfs.append(x2["tflops"])
                    if isinstance(x2.get("cos"), (int, float)):
                        coss.append(x2["cos"])
                L.append(
                    f"| {slabel} | `{impl}` / `{proj}` | {len(all_sp)} | {_fmt_spd(_geomean(all_sp))} | "
                    f"{_fmt_spd(_geomean(dec_sp))} | {_fmt_spd(_geomean(pre_sp))} | "
                    f"{_fmt_f(max(tfs) if tfs else None, 1)} | {_fmt_f(min(coss) if coss else None, 4)} |"
                )
        L.append("")
        if not any_moe:
            L.append("*(no MoE JSONL files found)*\n")
            continue

        # Highlight Family C Uniform + Shared + Padded detailed rows
        for skey, slabel in [("35a3_uniform", "35A3 Uniform Layer"), ("35a3_shared", "35A3 Shared Expert Layer"),
                             ("35a3_padded", "35A3 Padded Buckets"), ("30a3_uniform", "30A3 Uniform Layer")]:
            _, r0 = cd["moe"]["030"][skey]
            _, r2 = cd["moe"]["v2"][skey]
            layer_r0 = [x for x in r0 if x.get("proj") == "layer" and "us" in x]
            layer_r2 = [x for x in r2 if x.get("proj") == "layer" and "us" in x]
            if not layer_r0 and not layer_r2:
                continue
            L.append(f"<details><summary>Detailed {slabel} ({label})</summary>\n")
            L.append("| M (or B/L) | 0.3.0 µs | V2 µs | Speedup | V2 TF | V2 w_GB/s | V2 cos |")
            L.append("|---:|---:|---:|---:|---:|---:|---:|")
            m0 = {(x.get("M"), x.get("live")): x for x in layer_r0}
            m2 = {(x.get("M"), x.get("live")): x for x in layer_r2}
            for k in sorted(set(m0) | set(m2), key=lambda t: (t[0] or 0, t[1] or 0)):
                x0, x2 = m0.get(k, {}), m2.get(k, {})
                lbl = f"{k[0]}/{k[1]}" if k[1] is not None else str(k[0])
                L.append(
                    f"| {lbl} | {_fmt_f(x0.get('us'))} | {_fmt_f(x2.get('us'))} | "
                    f"{_fmt_spd(_spd(x0.get('us'), x2.get('us')))} | {_fmt_f(x2.get('tflops'), 1)} | "
                    f"{_fmt_f(x2.get('w_gbps'), 0)} | {_fmt_f(x2.get('cos'), 4)} |"
                )
            L.append("\n</details>\n")
    return L


def _render_section_attention(all_data: dict[str, dict]) -> list[str]:
    L = ["## 5. MXFP8 Flash Attention (RTX 5090 `sm_120`)", ""]
    cd = all_data.get("5090")
    if not cd or not cd["exists"]:
        L.append("*(RTX 5090 results not present)*\n")
        return L

    # 5a. Contiguous Prefill (Causal & Non-Causal)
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
        L.append("| Model | B | S | 0.3.0 µs | V2 µs | Speedup | V2 TF | SDPA µs | V2 vs SDPA | V2 cos |")
        L.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        spds = []
        for k in sorted(set(p0) | set(p2)):
            x0, x2 = p0.get(k, {}), p2.get(k, {})
            sp = _spd(x0.get("mxfp8_us"), x2.get("mxfp8_us"))
            if sp:
                spds.append(sp)
            L.append(
                f"| {k[0]} | {k[1]} | {k[2]} | {_fmt_f(x0.get('mxfp8_us'), 1)} | {_fmt_f(x2.get('mxfp8_us'), 1)} | "
                f"{_fmt_spd(sp)} | {_fmt_f(x2.get('mxfp8_tf'), 1)} | {_fmt_f(x2.get('sdpa_us'), 1)} | "
                f"{_fmt_spd(x2.get('speedup'))} | {_fmt_f(x2.get('cos'), 4)} |"
            )
        L.append(f"\n- **Geomean Speedup (0.3.0 → V2)**: {_fmt_spd(_geomean(spds))}\n")

    # 5b. Paged Prefill / Extend (15 sglang shapes)
    L.append("### 5.3 Paged Prefill / Extend (15 sglang Shapes, `page_size=32`)")
    L.append("")
    _, e0 = cd["attn"]["030"]["extend"]
    _, e2 = cd["attn"]["v2"]["extend"]
    em0 = {x.get("shape"): x for x in e0 if "t_fso_us" in x}
    em2 = {x.get("shape"): x for x in e2 if "t_fso_us" in x}
    if em0 or em2:
        L.append("| Shape | Mode | 0.3.0 µs | V2 µs | Speedup | V2 TF | Ref µs | V2 cos |")
        L.append("|:---|:---:|---:|---:|---:|---:|---:|---:|")
        spds = []
        for sh in [x.get("shape") for x in (e2 or e0) if "shape" in x]:
            x0, x2 = em0.get(sh, {}), em2.get(sh, {})
            sp = _spd(x0.get("t_fso_us"), x2.get("t_fso_us"))
            if sp:
                spds.append(sp)
            L.append(
                f"| `{sh}` | {(x2 or x0).get('mode', '—')} | {_fmt_f(x0.get('t_fso_us'), 1)} | "
                f"{_fmt_f(x2.get('t_fso_us'), 1)} | {_fmt_spd(sp)} | {_fmt_f(x2.get('tflops_fso'), 1)} | "
                f"{_fmt_f(x2.get('t_fi_us'), 1)} | {_fmt_f(x2.get('cos'), 4)} |"
            )
        L.append(f"\n- **Geomean Speedup (0.3.0 → V2)**: {_fmt_spd(_geomean(spds))}\n")
    else:
        L.append("*(not run / missing)*\n")

    # 5c. Paged Decode (CUDA Graph & Eager — bench_decode_table_5090.py + bench_qwen3_llama3.py)
    L.append("### 5.4 Paged Decode Attention — CUDA-Graph & Eager (`bench_decode_table_5090.py`)")
    L.append("")
    _, d0 = cd["attn"]["030"]["decode_table"]
    _, d2 = cd["attn"]["v2"]["decode_table"]
    dm0 = {(x.get("model"), x.get("B"), x.get("S")): x for x in d0 if "graph_us" in x}
    dm2 = {(x.get("model"), x.get("B"), x.get("S")): x for x in d2 if "graph_us" in x}
    if dm0 or dm2:
        L.append("| Model (Hq/Hkv/D) | (B, S) | Graph 0.3.0 µs | Graph V2 µs | Graph Spd | Eager 0.3.0 µs | Eager V2 µs | Eager Spd | SDPA Graph µs | V2 KV GB/s | V2 cos |")
        L.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        g_spds, e_spds = [], []
        for k in sorted(set(dm0) | set(dm2), key=lambda t: (t[1], t[2], t[0])):
            x0, x2 = dm0.get(k, {}), dm2.get(k, {})
            ref = x2 or x0
            gsp = _spd(x0.get("graph_us"), x2.get("graph_us"))
            esp = _spd(x0.get("eager_us"), x2.get("eager_us"))
            if gsp:
                g_spds.append(gsp)
            if esp:
                e_spds.append(esp)
            cfg = f"{ref.get('model')} ({ref.get('H_q')}/{ref.get('H_kv')}/{ref.get('D')})"
            L.append(
                f"| {cfg} | ({k[1]}, {k[2]}) | {_fmt_f(x0.get('graph_us'))} | {_fmt_f(x2.get('graph_us'))} | "
                f"{_fmt_spd(gsp)} | {_fmt_f(x0.get('eager_us'))} | {_fmt_f(x2.get('eager_us'))} | "
                f"{_fmt_spd(esp)} | {_fmt_f(x2.get('sdpa_graph_us'))} | {_fmt_f(x2.get('kv_gbps_graph'), 1)} | "
                f"{_fmt_f(x2.get('cos'), 4)} |"
            )
        L.append(f"\n- **Geomean Speedup**: CUDA-Graph = {_fmt_spd(_geomean(g_spds))}, Eager = {_fmt_spd(_geomean(e_spds))}\n")
    else:
        L.append("*(not run / missing)*\n")

    # 5d. V1 Decode Sweep (bench_qwen3_llama3.py decode mode)
    _, cd0 = cd["attn"]["030"]["causal_decode"]
    _, cd2 = cd["attn"]["v2"]["causal_decode"]
    dec0 = {(x["model"], x["B"], x["KV"]): x for x in cd0 if x.get("mode") == "decode"}
    dec2 = {(x["model"], x["B"], x["KV"]): x for x in cd2 if x.get("mode") == "decode"}
    if dec0 or dec2:
        L.append("### 5.5 Paged Decode V1 Sweep (`bench_qwen3_llama3.py`)")
        L.append("")
        L.append("| Model | B | KV | 0.3.0 µs | V2 µs | Speedup | SDPA µs | V2 vs SDPA | V2 cos |")
        L.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
        spds = []
        for k in sorted(set(dec0) | set(dec2)):
            x0, x2 = dec0.get(k, {}), dec2.get(k, {})
            sp = _spd(x0.get("mxfp8_us"), x2.get("mxfp8_us"))
            if sp:
                spds.append(sp)
            L.append(
                f"| {k[0]} | {k[1]} | {k[2]} | {_fmt_f(x0.get('mxfp8_us'), 1)} | {_fmt_f(x2.get('mxfp8_us'), 1)} | "
                f"{_fmt_spd(sp)} | {_fmt_f(x2.get('sdpa_us'), 1)} | {_fmt_spd(x2.get('speedup'))} | {_fmt_f(x2.get('cos'), 4)} |"
            )
        L.append(f"\n- **Geomean Speedup (0.3.0 → V2)**: {_fmt_spd(_geomean(spds))}\n")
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
        L.append("| Operator | Shapes | Geomean Speedup | Peak V2 GB/s |")
        L.append("|:---|---:|---:|---:|")
        for op in ops:
            keys = sorted([k for k in (set(m0) | set(m2)) if k[0] == op], key=lambda t: (t[1], t[2]))
            spds, gbps = [], []
            for k in keys:
                sp = _spd(m0.get(k, {}).get("us"), m2.get(k, {}).get("us"))
                if sp:
                    spds.append(sp)
                g2 = m2.get(k, {}).get("gbps")
                if isinstance(g2, (int, float)):
                    gbps.append(g2)
            L.append(f"| `{op}` | {len(keys)} | {_fmt_spd(_geomean(spds))} | {_fmt_f(max(gbps) if gbps else None, 1)} |")
        L.append("")
        L.append(f"<details><summary>Detailed Quantization & Router table ({label})</summary>\n")
        L.append("| Operator | M | K | 0.3.0 µs | V2 µs | Speedup | V2 GB/s |")
        L.append("|:---|---:|---:|---:|---:|---:|---:|")
        for op in ops:
            keys = sorted([k for k in (set(m0) | set(m2)) if k[0] == op], key=lambda t: (t[1], t[2]))
            for k in keys:
                x0, x2 = m0.get(k, {}), m2.get(k, {})
                L.append(
                    f"| `{op}` | {k[1]} | {k[2]} | {_fmt_f(x0.get('us'))} | {_fmt_f(x2.get('us'))} | "
                    f"{_fmt_spd(_spd(x0.get('us'), x2.get('us')))} | {_fmt_f(x2.get('gbps'), 1)} |"
                )
        L.append("\n</details>\n")
    return L


_CUPTI_FUSED_GEMM_EXCL = (
    "dense_mxfp8_quant",
    "dense_smallm",
    "prequant",
    "kernel_quant_out",
    "splitk_reduce_quant",
    "swapab_swiglu",
    "grouped_swiglu",
    "grouped_masked_swiglu",
    "2wg_swiglu",
    "sm120blockscaledkernel",
    "sm100moe",
    "fsosm100slotgemm",
)
_CUPTI_STANDALONE_QUANT_KEYS = (
    "quantize",
    "scale_1x128",
    "silu_chunk_mul_quant",
    "repack_fp8",
    "quant_",
)
_CUPTI_QWEN35_OTHER_KEYS = (
    "fillfunctor",
    "at::native::",
    "vectorized_elementwise",
    "elementwise_kernel",
    "cudafunctor",
)


def _reaggregate_cupti_categories(rec: dict, workload: str) -> dict[str, float]:
    """Losslessly re-aggregate CUPTI category totals from saved ``top_kernels``.

    Preserves each kernel's saved category except applying the exact overrides
    for standalone quant kernels inside ``namespace blockscale_gemm::`` and
    non-epilogue / torch elementwise kernels (e.g. ``FillFunctor``, ``CUDAFunctor_add``).
    Falls back to ``rec['categories_us']`` if ``top_kernels`` does not cover >=99%
    of ``cupti_sum_us``.
    """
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


def _clamp_cos(v: float | None) -> float | None:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return min(float(v), 1.0)
    return None


def _render_section_cupti(all_data: dict[str, dict], active_cards: list[tuple[str, str, int]]) -> list[str]:
    L = ["## 7. CUPTI Per-Kernel Breakdown (PDL On vs `FSO_DISABLE_PDL=1` Pure Compute Time)", ""]
    L.append(
        "> **DD-931 Methodology Note**: With PDL enabled (`pdl_on`), kernels overlap on GPU via "
        "`griddepcontrol.launch_dependents` / `wait`, so CUPTI per-kernel durations include CTA wait time "
        "and `cupti_sum_us` can exceed wall-clock `graph_us`. Running with `FSO_DISABLE_PDL=1` (`pdl_off`) "
        "eliminates PDL overlap and isolates pure per-kernel compute/memory execution time."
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

        # Audio Tower 32L (both 0.3.0 and V2 side-by-side)
        t0 = {(x.get("M"), x.get("mode"), x.get("pdl_mode")): x for x in (c0.get("audio_tower_32l", []) if c0 else [])}
        t2 = {(x.get("M"), x.get("mode"), x.get("pdl_mode")): x for x in (c2.get("audio_tower_32l", []) if c2 else [])}
        if t0 or t2:
            L.append("#### Audio Tower 32-Layer Composite (0.3.0 / V2 Side-by-Side, µs)")
            L.append("")
            L.append(
                "| M | Mode | PDL | Graph 0.3.0 / V2 µs (Spd) | CUPTI Sum 0.3.0 / V2 µs | "
                "CUPTI Union 0.3.0 / V2 µs | PDL Overlap 0.3.0 / V2 µs | "
                "GEMM 0.3.0 / V2 µs | Quant 0.3.0 / V2 µs | Epilogue_Torch 0.3.0 / V2 µs | Other 0.3.0 / V2 µs |"
            )
            L.append("|---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
            for k in sorted(set(t0) | set(t2), key=lambda x: (x[0] or 0, x[1] or "", 0 if x[2] == "pdl_on" else 1)):
                x0, x2 = t0.get(k, {}), t2.get(k, {})
                if ("na" in x0 or not x0) and ("na" in x2 or not x2) and "graph_us" not in x0 and "graph_us" not in x2:
                    na_msg = x2.get("na") or x0.get("na") or "n/a"
                    L.append(f"| {k[0]} | `{k[1]}` | `{k[2]}` | n/a ({na_msg}) | — | — | — | — | — | — | — |")
                    continue
                cu0 = _reaggregate_cupti_categories(x0, "audio_tower_32l")
                cu2 = _reaggregate_cupti_categories(x2, "audio_tower_32l")

                def p_us(v0, v2) -> str:
                    return f"{_fmt_f(v0, 1)} / {_fmt_f(v2, 1)}"

                g0, g2 = x0.get("graph_us"), x2.get("graph_us")
                L.append(
                    f"| {k[0]} | `{k[1]}` | `{k[2]}` | {_fmt_f(g0, 1)} / {_fmt_f(g2, 1)} ({_fmt_spd(_spd(g0, g2))}) | "
                    f"{p_us(x0.get('cupti_sum_us'), x2.get('cupti_sum_us'))} | "
                    f"{p_us(x0.get('cupti_union_us'), x2.get('cupti_union_us'))} | "
                    f"{p_us(x0.get('pdl_overlap_us'), x2.get('pdl_overlap_us'))} | "
                    f"{p_us(cu0.get('GEMM'), cu2.get('GEMM'))} | "
                    f"{p_us(cu0.get('Quant'), cu2.get('Quant'))} | "
                    f"{p_us(cu0.get('Epilogue_Torch'), cu2.get('Epilogue_Torch'))} | "
                    f"{p_us(cu0.get('Other'), cu2.get('Other'))} |"
                )
            L.append("")

        # Qwen3.5-35B-A3B 40L (both 0.3.0 and V2 side-by-side)
        q0 = {(x.get("case_id"), x.get("pdl_mode")): x for x in (c0.get("qwen35_35a3_40l", []) if c0 else [])}
        q2 = {(x.get("case_id"), x.get("pdl_mode")): x for x in (c2.get("qwen35_35a3_40l", []) if c2 else [])}
        if q0 or q2:
            L.append("#### Qwen3.5-35B-A3B 40-Layer Operator Chain (0.3.0 / V2 Side-by-Side, ms)")
            L.append("")
            L.append(
                "| Case | PDL | Graph 0.3.0 / V2 ms (Spd) | CUPTI Sum 0.3.0 / V2 ms | "
                "CUPTI Union 0.3.0 / V2 ms | PDL Overlap 0.3.0 / V2 ms | "
                "Dense_GEMM 0.3.0 / V2 ms | MoE_GEMM 0.3.0 / V2 ms | Routing/Combine 0.3.0 / V2 ms | "
                "Quant 0.3.0 / V2 ms | Other 0.3.0 / V2 ms |"
            )
            L.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
            order_map = {"M1": 0, "M256": 1, "M4096": 2, "padded_256_1": 3}
            for k in sorted(set(q0) | set(q2), key=lambda x: (order_map.get(x[0], 9), x[0] or "", 0 if x[1] == "pdl_on" else 1)):
                x0, x2 = q0.get(k, {}), q2.get(k, {})
                cu0 = _reaggregate_cupti_categories(x0, "qwen35_35a3_40l")
                cu2 = _reaggregate_cupti_categories(x2, "qwen35_35a3_40l")

                def to_ms(v) -> float | None:
                    return (float(v) / 1000.0) if isinstance(v, (int, float)) else None

                def p_ms(v0, v2) -> str:
                    return f"{_fmt_f(to_ms(v0), 3)} / {_fmt_f(to_ms(v2), 3)}"

                g0, g2 = x0.get("graph_ms"), x2.get("graph_ms")
                L.append(
                    f"| `{k[0]}` | `{k[1]}` | {_fmt_f(g0, 3)} / {_fmt_f(g2, 3)} ({_fmt_spd(_spd(g0, g2))}) | "
                    f"{p_ms(x0.get('cupti_sum_us'), x2.get('cupti_sum_us'))} | "
                    f"{p_ms(x0.get('cupti_union_us'), x2.get('cupti_union_us'))} | "
                    f"{p_ms(x0.get('pdl_overlap_us'), x2.get('pdl_overlap_us'))} | "
                    f"{p_ms(cu0.get('Dense_GEMM'), cu2.get('Dense_GEMM'))} | "
                    f"{p_ms(cu0.get('MoE_GEMM'), cu2.get('MoE_GEMM'))} | "
                    f"{p_ms(cu0.get('MoE_Routing_Combine'), cu2.get('MoE_Routing_Combine'))} | "
                    f"{p_ms(cu0.get('Quant'), cu2.get('Quant'))} | "
                    f"{p_ms(cu0.get('Other'), cu2.get('Other'))} |"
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
        # Per-family rollup
        res = p.get("results", [])
        fams = sorted({r.get("op_family") for r in res})
        L.append("| Op Family | Passed / Total | Min `cos(V2, 0.3.0)` | Max `rel_l2` | Worst `cos_delta` | NaN/Inf |")
        L.append("|:---|---:|---:|---:|---:|---:|")
        for fam in fams:
            fr = [r for r in res if r.get("op_family") == fam]
            ok_cnt = sum(1 for r in fr if r.get("pass"))
            min_cos = min(
                (_clamp_cos(r["cos_v2_030"]) for r in fr if isinstance(r.get("cos_v2_030"), (int, float))),
                default=None,
            )
            max_l2 = max((r["rel_l2_v2_030"] for r in fr if isinstance(r.get("rel_l2_v2_030"), (int, float))), default=None)
            deltas = [r["cos_delta"] for r in fr if isinstance(r.get("cos_delta"), (int, float))]
            min_d = min(deltas) if deltas else None
            nans = sum(1 for r in fr if r.get("has_nan_inf"))
            L.append(
                f"| `{fam}` | {ok_cnt}/{len(fr)} | {_fmt_f(min_cos, 6)} | {_fmt_f(max_l2, 5)} | "
                f"{_fmt_f(min_d, 6)} | {nans} |"
            )
        L.append("")

        # Any failed rows prominently shown, plus full collapsible table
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


def generate_report(results_root: str, cards_filter: list[str] | None = None) -> str:
    active_cards = [c for c in CARDS if not cards_filter or c[0] in cards_filter]
    all_data = {card: _load_card_data(results_root, card, sm) for card, _, sm in active_cards}

    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    present_labels = [lbl for card, lbl, _ in active_cards if all_data[card]["exists"]]

    L = [
        "# fish-scales-ops V2 vs 0.3.0 — Head-to-Head Operator A/B Benchmark Report",
        "",
        f"- **Generated (UTC)**: `{ts}`",
        f"- **Results Root**: `{os.path.abspath(results_root)}`",
        f"- **Cards Present**: {', '.join(present_labels) if present_labels else '*(none found)*'}",
        "- **Protocol**: Pure operator benchmarks (zero inference engines), exact V1 shapes/seeds/routing, Cold-L2 weight rotation (`R * active_bytes >= 2 * L2`), CUDA-Graph capture & replay (plus Eager mode for RTX 5090 decode attention), isolated subprocess per cell, CUPTI per-kernel breakdown (PDL on vs `FSO_DISABLE_PDL=1`).",
        "- **Layout**: Organized **by Operator first, then by GPU Card (H200 / B300 / RTX 5090) under each operator**.",
        "",
    ]

    L.extend(_render_executive_summary(all_data, active_cards))
    L.extend(_render_key_workload_rollup(all_data))
    L.extend(_render_section_dense_gemm(all_data, active_cards))
    L.extend(_render_section_mlp_fwd(all_data, active_cards))
    L.extend(_render_section_issue12(all_data, active_cards))
    L.extend(_render_section_moe(all_data, active_cards))
    L.extend(_render_section_attention(all_data))
    L.extend(_render_section_quant(all_data, active_cards))
    L.extend(_render_section_cupti(all_data, active_cards))
    L.extend(_render_section_parity(all_data, active_cards))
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
        print(f"Wrote A/B Markdown report to {args.out}")


if __name__ == "__main__":
    main()
