#!/usr/bin/env python3
"""GitHub-Markdown report and A/B diff tool for bench/run_perf_sm120.py JSONL outputs.

Subcommands:
  python3 bench/perf_report.py summary <file.jsonl> [--markdown] [--suite ...] [--regime ...]
  python3 bench/perf_report.py diff <base.jsonl> <cand.jsonl> [--markdown] [--suite ...] [--regime ...]

Pure Python 3 standard library (zero GPU / PyTorch dependency).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

SUITE_ORDER = ("quant", "dense", "cubic", "moe", "attention")
REGIME_ORDER = {"cold_dram": 0, "l2_hot": 1}
DASH = "—"
CLOCK_DRIFT_WARN_MHZ = 30.0


def load_jsonl(path: str | Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Load a run_perf_sm120 JSONL file into (meta, deduplicated_cell_rows)."""
    meta: dict[str, Any] | None = None
    ordered_keys: list[tuple[str, str, str]] = []
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}

    with open(path, "r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
            if obj.get("kind") == "meta":
                if meta is None:
                    meta = obj
                continue
            suite = str(obj.get("suite", "unknown"))
            cell = str(obj.get("cell", "unknown"))
            regime = str(obj.get("cache_regime", "cold_dram"))
            key = (suite, cell, regime)
            if key not in by_key:
                ordered_keys.append(key)
            by_key[key] = obj

    return meta, [by_key[k] for k in ordered_keys]


def geomean(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None and v > 0.0 and math.isfinite(v)]
    if not vals:
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _ordered_suites(suites_seen: set[str]) -> list[str]:
    known = [s for s in SUITE_ORDER if s in suites_seen]
    extra = sorted(s for s in suites_seen if s not in SUITE_ORDER)
    return known + extra


def _fmt_us(v: Any) -> str:
    if v is None:
        return DASH
    fv = float(v)
    return f"{fv:.2f}" if fv < 1000.0 else f"{fv:.1f}"


def _fmt_tf(v: Any) -> str:
    if v is None:
        return DASH
    return f"{float(v):.1f}"


def _fmt_pct(v: Any) -> str:
    if v is None:
        return DASH
    return f"{float(v):.1f}%"


def _fmt_gbps(v: Any) -> str:
    if v is None:
        return DASH
    return f"{float(v):.1f}"


def _fmt_speedup(v: float | None) -> str:
    if v is None:
        return DASH
    return f"{v:.2f}x"


def _fmt_clk(v: Any) -> str:
    if v is None:
        return DASH
    return f"{float(v):.0f}"


def _fmt_replay(row: dict[str, Any] | None) -> str:
    if row is None:
        return DASH
    if row.get("error"):
        return "ERR"
    rv = row.get("replay_ok")
    if rv is True:
        return "PASS"
    if rv is False:
        return "FAIL"
    return DASH


def _safe_dram_mbu(row: dict[str, Any] | None) -> float | None:
    """Enforce anti-hack invariant at report time: l2_hot NEVER reports DRAM MBU."""
    if row is None:
        return None
    if row.get("cache_regime") != "cold_dram":
        return None
    v = row.get("mbu_pct_dram")
    return float(v) if v is not None else None


def _median_clock(rows: list[dict[str, Any]]) -> float | None:
    clks = [float(r["sm_clock_mhz"]) for r in rows if r.get("sm_clock_mhz") is not None]
    if not clks:
        return None
    return statistics.median(clks)


def _git_commit_of(meta: dict[str, Any] | None, rows: list[dict[str, Any]]) -> str:
    if meta and meta.get("git_commit"):
        return str(meta["git_commit"])
    for r in rows:
        if r.get("git_commit"):
            return str(r["git_commit"])
    return "unknown"


def _render_md_table(headers: list[str], alignments: list[str], rows: list[list[str]]) -> str:
    """Render a crisp, column-aligned GitHub-Flavored Markdown table."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _pad(text: str, width: int, align: str) -> str:
        if align == "right":
            return text.rjust(width)
        if align == "center":
            return text.center(width)
        return text.ljust(width)

    def _sep(width: int, align: str) -> str:
        w = max(3, width)
        if align == "right":
            return "-" * (w - 1) + ":"
        if align == "center":
            return ":" + "-" * (w - 2) + ":"
        return "-" * w

    lines = [
        "| " + " | ".join(_pad(h, widths[i], alignments[i]) for i, h in enumerate(headers)) + " |",
        "| " + " | ".join(_sep(widths[i], alignments[i]) for i in range(len(headers))) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_pad(row[i], widths[i], alignments[i]) for i in range(len(headers))) + " |")
    return "\n".join(lines)


def _filter_rows(
    rows: list[dict[str, Any]],
    suites_arg: str | None,
    regime_arg: str,
) -> list[dict[str, Any]]:
    keep_suites = (
        {s.strip().lower() for s in suites_arg.split(",") if s.strip()} if suites_arg else None
    )
    out = []
    for r in rows:
        if keep_suites is not None and str(r.get("suite", "")).lower() not in keep_suites:
            continue
        if regime_arg != "all" and r.get("cache_regime") != regime_arg:
            continue
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# Subcommand: summary
# ---------------------------------------------------------------------------


def format_summary(
    path: str | Path,
    meta: dict[str, Any] | None,
    rows: list[dict[str, Any]],
) -> str:
    parts: list[str] = []
    dev = (meta or {}).get("device_name", "NVIDIA GeForce RTX 5090 (sm_120)")
    fso_ver = (meta or {}).get("fso_version", "unknown")
    fso_path = (meta or {}).get("fso_path", str(path))
    commit = _git_commit_of(meta, rows)
    med_clk = _median_clock(rows)
    peak_tf_spec = (meta or {}).get("peak_tflops_2407", 838.0)
    peak_bw_spec = (meta or {}).get("peak_gbps_dram", 1792.0)

    parts.append(f"# RTX 5090 SM120 Benchmark Summary — `{Path(path).name}`")
    parts.append("")
    parts.append(f"- **Device**: {dev}")
    parts.append(f"- **Package**: `fish_scales_ops {fso_ver}` (`{fso_path}`, commit `{commit}`)")
    parts.append(
        f"- **Ceilings**: `{peak_tf_spec:.1f} TFLOPS` FP8/MXFP8 @ 2407 MHz | "
        f"`{peak_bw_spec:.1f} GB/s` GDDR7 DRAM | median SM clock: `{_fmt_clk(med_clk)} MHz`"
    )
    parts.append("")

    if not rows:
        parts.append("_No benchmark rows found._")
        return "\n".join(parts)

    suites = _ordered_suites({str(r.get("suite", "unknown")) for r in rows})
    suite_rollups: list[list[str]] = []
    errors: list[str] = []

    headers = ["cell", "regime", "graph_us", "tflops", "MFU%", "gbps", "DRAM_MBU%", "sm_clk_mhz", "replay_ok"]
    aligns = ["left", "left", "right", "right", "right", "right", "right", "right", "center"]

    for suite in suites:
        srows = [r for r in rows if str(r.get("suite", "unknown")) == suite]
        srows.sort(key=lambda r: (REGIME_ORDER.get(str(r.get("cache_regime")), 9), str(r.get("cell"))))
        table_rows: list[list[str]] = []
        tfs: list[float] = []
        mfus: list[float] = []
        cold_mbus: list[float] = []
        cold_gbps: list[float] = []
        rep_total = 0
        rep_pass = 0

        for r in srows:
            mbu = _safe_dram_mbu(r)
            if r.get("tflops") is not None:
                tfs.append(float(r["tflops"]))
            if r.get("mfu_pct_2407") is not None:
                mfus.append(float(r["mfu_pct_2407"]))
            if mbu is not None:
                cold_mbus.append(mbu)
                if r.get("gbps") is not None:
                    cold_gbps.append(float(r["gbps"]))
            if r.get("replay_ok") is not None:
                rep_total += 1
                if r["replay_ok"] is True:
                    rep_pass += 1
            if r.get("error"):
                errors.append(f"`{suite}/{r.get('cell')}` ({r.get('cache_regime')}): {r['error']}")
            elif r.get("replay_ok") is False:
                errors.append(
                    f"`{suite}/{r.get('cell')}` ({r.get('cache_regime')}) REPLAY FAIL: "
                    f"{r.get('replay_error', 'mismatch')}"
                )

            table_rows.append(
                [
                    str(r.get("cell", "unknown")),
                    str(r.get("cache_regime", "cold_dram")),
                    _fmt_us(r.get("graph_us")),
                    _fmt_tf(r.get("tflops")),
                    _fmt_pct(r.get("mfu_pct_2407")),
                    _fmt_gbps(r.get("gbps")),
                    _fmt_pct(mbu),
                    _fmt_clk(r.get("sm_clock_mhz")),
                    _fmt_replay(r),
                ]
            )

        peak_tf = max(tfs) if tfs else None
        peak_mfu = max(mfus) if mfus else None
        peak_bw = max(cold_gbps) if cold_gbps else None
        peak_mbu = max(cold_mbus) if cold_mbus else None
        s_clk = _median_clock(srows)
        rep_str = f"{rep_pass}/{rep_total}" if rep_total else DASH

        table_rows.append(
            [
                f"**peak / median ({len(srows)} cells)**",
                DASH,
                DASH,
                f"**{_fmt_tf(peak_tf)}**" if peak_tf is not None else DASH,
                f"**{_fmt_pct(peak_mfu)}**" if peak_mfu is not None else DASH,
                f"**{_fmt_gbps(peak_bw)}**" if peak_bw is not None else DASH,
                f"**{_fmt_pct(peak_mbu)}**" if peak_mbu is not None else DASH,
                f"**{_fmt_clk(s_clk)}**" if s_clk is not None else DASH,
                f"**{rep_str}**" if rep_total else DASH,
            ]
        )

        parts.append(f"## Suite: `{suite}`")
        parts.append("")
        parts.append(_render_md_table(headers, aligns, table_rows))
        parts.append("")

        suite_rollups.append(
            [
                suite,
                str(len(srows)),
                _fmt_tf(peak_tf),
                _fmt_pct(peak_mfu),
                _fmt_gbps(peak_bw),
                _fmt_pct(peak_mbu),
                _fmt_clk(s_clk),
                rep_str,
            ]
        )

    parts.append("## Overall Summary")
    parts.append("")
    parts.append(
        _render_md_table(
            ["suite", "cells", "peak_tflops", "peak_MFU%", "peak_cold_gbps", "peak_DRAM_MBU%", "med_clk_mhz", "replay"],
            ["left", "right", "right", "right", "right", "right", "right", "center"],
            suite_rollups,
        )
    )

    if errors:
        parts.append("")
        parts.append("### Errors / Replay Failures")
        for err in errors:
            parts.append(f"- {err}")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Subcommand: diff
# ---------------------------------------------------------------------------


def format_diff(
    base_path: str | Path,
    cand_path: str | Path,
    base_meta: dict[str, Any] | None,
    base_rows: list[dict[str, Any]],
    cand_meta: dict[str, Any] | None,
    cand_rows: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Build GitHub Markdown diff report and structured stats for regression checks."""
    base_map = {(str(r["suite"]), str(r["cell"]), str(r.get("cache_regime", "cold_dram"))): r for r in base_rows}
    cand_map = {(str(r["suite"]), str(r["cell"]), str(r.get("cache_regime", "cold_dram"))): r for r in cand_rows}

    all_keys_ordered: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for r in cand_rows + base_rows:
        k = (str(r["suite"]), str(r["cell"]), str(r.get("cache_regime", "cold_dram")))
        if k not in seen:
            seen.add(k)
            all_keys_ordered.append(k)

    base_commit = _git_commit_of(base_meta, base_rows)
    cand_commit = _git_commit_of(cand_meta, cand_rows)
    base_clk = _median_clock(base_rows)
    cand_clk = _median_clock(cand_rows)

    parts: list[str] = []
    parts.append(f"# RTX 5090 SM120 Perf Diff — `{Path(base_path).name}` vs `{Path(cand_path).name}`")
    parts.append("")
    parts.append(
        f"- **Base**: `{Path(base_path).name}` (commit `{base_commit}`, "
        f"fso `{(base_meta or {}).get('fso_version', 'unknown')}`, median SM clock `{_fmt_clk(base_clk)} MHz`)"
    )
    parts.append(
        f"- **Cand**: `{Path(cand_path).name}` (commit `{cand_commit}`, "
        f"fso `{(cand_meta or {}).get('fso_version', 'unknown')}`, median SM clock `{_fmt_clk(cand_clk)} MHz`)"
    )
    parts.append(
        "- **Ceilings**: `838.0 TFLOPS` FP8/MXFP8 @ 2407 MHz (`MFU%`) | "
        "`1792.0 GB/s` GDDR7 DRAM (`DRAM_MBU%`, `cold_dram` only; `l2_hot` reports `—`)"
    )
    if base_clk is not None and cand_clk is not None and abs(base_clk - cand_clk) > CLOCK_DRIFT_WARN_MHZ:
        parts.append(
            f"- **WARNING (SM Clock Drift)**: base median `{base_clk:.0f} MHz` vs cand median "
            f"`{cand_clk:.0f} MHz` (delta `{cand_clk - base_clk:+.0f} MHz` > `{CLOCK_DRIFT_WARN_MHZ:.0f} MHz`)"
        )
    parts.append("")

    suites = _ordered_suites({k[0] for k in all_keys_ordered})
    headers = [
        "cell",
        "regime",
        "base_us",
        "cand_us",
        "speedup (x)",
        "cand_tflops",
        "MFU%",
        "cand_gbps",
        "DRAM_MBU%",
        "replay_ok",
    ]
    aligns = ["left", "left", "right", "right", "right", "right", "right", "right", "right", "center"]

    all_speedups: list[float] = []
    all_mfus: list[float] = []
    all_mbus: list[float] = []
    suite_rollups: list[list[str]] = []
    errors: list[str] = []
    min_speedup: float | None = None
    any_replay_fail = False
    any_error = False

    for suite in suites:
        skeys = [k for k in all_keys_ordered if k[0] == suite]
        skeys.sort(key=lambda k: (REGIME_ORDER.get(k[2], 9), k[1]))

        table_rows: list[list[str]] = []
        s_speedups: list[float] = []
        s_cold_speedups: list[float] = []
        s_hot_speedups: list[float] = []
        s_mfus: list[float] = []
        s_mbus: list[float] = []
        rep_total = 0
        rep_pass = 0

        for key in skeys:
            _, cell, regime = key
            b = base_map.get(key)
            c = cand_map.get(key)
            b_us = b.get("graph_us") if b else None
            c_us = c.get("graph_us") if c else None
            sp = (float(b_us) / float(c_us)) if (b_us is not None and c_us is not None and float(c_us) > 0) else None

            if sp is not None:
                s_speedups.append(sp)
                all_speedups.append(sp)
                if regime == "cold_dram":
                    s_cold_speedups.append(sp)
                elif regime == "l2_hot":
                    s_hot_speedups.append(sp)
                min_speedup = sp if min_speedup is None else min(min_speedup, sp)

            c_tf = c.get("tflops") if c else None
            c_mfu = c.get("mfu_pct_2407") if c else None
            c_gbps = c.get("gbps") if c else None
            c_mbu = _safe_dram_mbu(c)

            if c_mfu is not None:
                s_mfus.append(float(c_mfu))
                all_mfus.append(float(c_mfu))
            if c_mbu is not None:
                s_mbus.append(c_mbu)
                all_mbus.append(c_mbu)

            if c is not None:
                if c.get("error"):
                    any_error = True
                    errors.append(f"cand `{suite}/{cell}` ({regime}): {c['error']}")
                if c.get("replay_ok") is not None:
                    rep_total += 1
                    if c["replay_ok"] is True:
                        rep_pass += 1
                    else:
                        any_replay_fail = True
                        errors.append(
                            f"cand `{suite}/{cell}` ({regime}) REPLAY FAIL: {c.get('replay_error', 'mismatch')}"
                        )
            if b is not None and b.get("error"):
                errors.append(f"base `{suite}/{cell}` ({regime}): {b['error']}")

            table_rows.append(
                [
                    cell,
                    regime,
                    _fmt_us(b_us),
                    _fmt_us(c_us),
                    _fmt_speedup(sp),
                    _fmt_tf(c_tf),
                    _fmt_pct(c_mfu),
                    _fmt_gbps(c_gbps),
                    _fmt_pct(c_mbu),
                    _fmt_replay(c),
                ]
            )

        gm = geomean(s_speedups)
        peak_mfu = max(s_mfus) if s_mfus else None
        peak_mbu = max(s_mbus) if s_mbus else None
        rep_str = f"{rep_pass}/{rep_total}" if rep_total else DASH

        table_rows.append(
            [
                f"**geomean ({len(s_speedups)}/{len(skeys)} matched)**",
                DASH,
                DASH,
                DASH,
                f"**{_fmt_speedup(gm)}**" if gm is not None else DASH,
                DASH,
                f"**{_fmt_pct(peak_mfu)}**" if peak_mfu is not None else DASH,
                DASH,
                f"**{_fmt_pct(peak_mbu)}**" if peak_mbu is not None else DASH,
                f"**{rep_str}**" if rep_total else DASH,
            ]
        )

        parts.append(f"## Suite: `{suite}`")
        parts.append("")
        parts.append(_render_md_table(headers, aligns, table_rows))
        if s_cold_speedups and s_hot_speedups:
            c_lbl = "cell" if len(s_cold_speedups) == 1 else "cells"
            h_lbl = "cell" if len(s_hot_speedups) == 1 else "cells"
            parts.append("")
            parts.append(
                f"_Regime breakdown (`{suite}`): "
                f"`cold_dram` geomean = **{_fmt_speedup(geomean(s_cold_speedups))}** ({len(s_cold_speedups)} {c_lbl}), "
                f"`l2_hot` geomean = **{_fmt_speedup(geomean(s_hot_speedups))}** ({len(s_hot_speedups)} {h_lbl})_"
            )
        parts.append("")

        suite_rollups.append(
            [
                suite,
                f"{len(s_speedups)}/{len(skeys)}",
                _fmt_speedup(gm),
                _fmt_speedup(min(s_speedups) if s_speedups else None),
                _fmt_speedup(max(s_speedups) if s_speedups else None),
                _fmt_pct(peak_mfu),
                _fmt_pct(peak_mbu),
                rep_str,
            ]
        )

    overall_gm = geomean(all_speedups)
    overall_peak_mfu = max(all_mfus) if all_mfus else None
    overall_peak_mbu = max(all_mbus) if all_mbus else None
    suite_rollups.append(
        [
            "**ALL SUITES**",
            f"**{len(all_speedups)}/{len(all_keys_ordered)}**",
            f"**{_fmt_speedup(overall_gm)}**" if overall_gm is not None else DASH,
            f"**{_fmt_speedup(min(all_speedups) if all_speedups else None)}**",
            f"**{_fmt_speedup(max(all_speedups) if all_speedups else None)}**",
            f"**{_fmt_pct(overall_peak_mfu)}**" if overall_peak_mfu is not None else DASH,
            f"**{_fmt_pct(overall_peak_mbu)}**" if overall_peak_mbu is not None else DASH,
            "**FAIL**" if any_replay_fail else ("**PASS**" if any(r.get("replay_ok") is True for r in cand_rows) else DASH),
        ]
    )

    parts.append("## Overall Geomean Summary")
    parts.append("")
    parts.append(
        _render_md_table(
            ["suite", "matched", "geomean", "min", "max", "peak_MFU%", "peak_DRAM_MBU%", "replay_ok"],
            ["left", "right", "right", "right", "right", "right", "right", "center"],
            suite_rollups,
        )
    )

    if errors:
        parts.append("")
        parts.append("### Errors / Replay Failures")
        for err in errors:
            parts.append(f"- {err}")

    stats = {
        "matched": len(all_speedups),
        "overall_geomean": overall_gm,
        "min_speedup": min_speedup,
        "any_replay_fail": any_replay_fail,
        "any_error": any_error,
    }
    return "\n".join(parts), stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="GitHub-Markdown summary and A/B diff renderer for bench/run_perf_sm120.py JSONL files."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_diff = sub.add_parser("diff", help="Compare <base.jsonl> against <cand.jsonl> grouped by suite.")
    p_diff.add_argument("base", type=str, help="Baseline JSONL file (e.g. 0.3.0).")
    p_diff.add_argument("cand", type=str, help="Candidate JSONL file (e.g. fish-scales-ops V2).")
    p_diff.add_argument("--markdown", action="store_true", help="Emit pure GitHub-Flavored Markdown (default format).")
    p_diff.add_argument("--suite", type=str, default=None, help="Optional comma-separated suite filter.")
    p_diff.add_argument(
        "--regime",
        choices=("all", "cold_dram", "l2_hot"),
        default="all",
        help="Optional cache regime filter (default: all).",
    )
    p_diff.add_argument(
        "--fail-regression",
        type=float,
        default=None,
        help="Exit non-zero if any matched cell has speedup < RATIO or any cand cell failed replay/errored.",
    )

    p_sum = sub.add_parser("summary", help="Summarize a single JSONL benchmark run grouped by suite.")
    p_sum.add_argument("file", type=str, help="Input JSONL file from run_perf_sm120.py.")
    p_sum.add_argument("--markdown", action="store_true", help="Emit pure GitHub-Flavored Markdown (default format).")
    p_sum.add_argument("--suite", type=str, default=None, help="Optional comma-separated suite filter.")
    p_sum.add_argument(
        "--regime",
        choices=("all", "cold_dram", "l2_hot"),
        default="all",
        help="Optional cache regime filter (default: all).",
    )

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "summary":
        meta, rows = load_jsonl(args.file)
        rows = _filter_rows(rows, args.suite, args.regime)
        print(format_summary(args.file, meta, rows))
        return 0

    if args.cmd == "diff":
        b_meta, b_rows = load_jsonl(args.base)
        c_meta, c_rows = load_jsonl(args.cand)
        b_rows = _filter_rows(b_rows, args.suite, args.regime)
        c_rows = _filter_rows(c_rows, args.suite, args.regime)
        report, stats = format_diff(args.base, args.cand, b_meta, b_rows, c_meta, c_rows)
        print(report)
        if args.fail_regression is not None:
            bad_speedup = stats["min_speedup"] is not None and stats["min_speedup"] < args.fail_regression
            if bad_speedup or stats["any_replay_fail"] or stats["any_error"]:
                return 1
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
