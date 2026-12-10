"""Shared benchmark methodology, Cold-L2, telemetry, and provenance helpers.

Strictly lives inside ``bench/`` and NEVER imports ``torch`` at module import
time so parent orchestrators remain 100% safe under B300 ``Exclusive_Process``.

Delegates core GPU timing/rotation primitives to ``tests/utils/bench.py`` when
available inside the repository (without altering ``PYTHONPATH`` precedence for
``fish_scales_ops`` 0.3.0 vs V2 isolation), with clean standalone fallbacks if
``bench/`` is copied standalone to a remote host.
"""
from __future__ import annotations

import hashlib
import math
import os
import shlex
import statistics
import subprocess
import sys
from typing import Any


BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)
MIB = 1024 * 1024

_SOURCE_EXTS = (".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc", ".c")
_EXCLUDE_DIRS = {"__pycache__", "_nvrtc", "build", "_lib", ".git", ".pytest_cache", "dist", "egg-info"}
_EXCLUDE_EXTS = (".so", ".o", ".a", ".cubin", ".ptx", ".fatbin", ".pyc", ".pyo")


def _import_tests_bench():
    """Import ``tests.utils.bench`` without shadowing ``PYTHONPATH`` for ``fish_scales_ops``."""
    bench_py = os.path.join(REPO_ROOT, "tests", "utils", "bench.py")
    if not os.path.isfile(bench_py):
        return None
    added = False
    if REPO_ROOT not in sys.path:
        # Append (never prepend) so PYTHONPATH (0.3.0 vs V2) always takes precedence
        sys.path.append(REPO_ROOT)
        added = True
    try:
        from tests.utils import bench as tb  # type: ignore[import-not-found]

        return tb
    except Exception:  # noqa: BLE001
        if added and REPO_ROOT in sys.path:
            sys.path.remove(REPO_ROOT)
        return None


# ---------------------------------------------------------------------------
# Pure-CPU provenance helpers (safe in parent process, zero torch/CUDA)
# ---------------------------------------------------------------------------
def _find_git_root(start_dir: str, max_up: int = 16) -> str | None:
    for base in (os.path.abspath(start_dir), os.path.realpath(start_dir)):
        cur = base
        if os.path.isfile(cur):
            cur = os.path.dirname(cur)
        for _ in range(max_up + 1):
            if os.path.exists(os.path.join(cur, ".git")):
                return cur
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    return None


def _git_info(git_root: str) -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            p = subprocess.run(
                ["git", "-C", git_root] + args,
                capture_output=True, text=True, timeout=10,
            )
            return p.stdout.strip() if p.returncode == 0 else None
        except Exception:  # noqa: BLE001
            return None

    commit = _run(["rev-parse", "HEAD"])
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    status = _run(["status", "--porcelain"])
    return {
        "git_root": git_root,
        "git_commit": commit,
        "git_commit_short": commit[:12] if commit else None,
        "git_branch": branch,
        "git_dirty": bool(status) if status is not None else None,
    }


def compute_source_tree_sha256(fso_path: str) -> tuple[str | None, int, list[str]]:
    """Compute canonical SHA256 over ``csrc/``, ``kernels/``, and ``python/fish_scales_ops/``.

    Excludes ``_nvrtc/``, ``__pycache__/``, ``build/``, and binary artifacts
    (``.so``, ``.o``, ``.cubin``, ``.ptx``) so source-tree identity is 100%
    reproducible even for non-git kits (e.g. ``5090:~/fso-030-kit``).
    """
    abs_p = os.path.abspath(fso_path)
    if os.path.basename(abs_p) == "python":
        tree_root = os.path.dirname(abs_p)
        pkg_dir = os.path.join(abs_p, "fish_scales_ops")
    elif os.path.basename(abs_p) == "fish_scales_ops":
        pkg_dir = abs_p
        parent = os.path.dirname(abs_p)
        tree_root = os.path.dirname(parent) if os.path.basename(parent) == "python" else parent
    else:
        tree_root = abs_p
        pkg_dir = os.path.join(abs_p, "python", "fish_scales_ops")
        if not os.path.isdir(pkg_dir):
            pkg_dir = os.path.join(abs_p, "fish_scales_ops")

    roots_to_scan: list[tuple[str, str]] = []
    for sub in ("csrc", "kernels"):
        cand = os.path.join(tree_root, sub)
        if os.path.isdir(cand):
            roots_to_scan.append((sub, cand))
    if os.path.isdir(pkg_dir):
        roots_to_scan.append(("python/fish_scales_ops", pkg_dir))

    files: list[tuple[str, str]] = []
    for prefix, rdir in roots_to_scan:
        for dirpath, dirnames, filenames in os.walk(rdir):
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in _EXCLUDE_DIRS and not d.endswith(".egg-info")
            )
            for fn in sorted(filenames):
                if fn.endswith(_EXCLUDE_EXTS) or ".so." in fn:
                    continue
                if not fn.endswith(_SOURCE_EXTS):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.join(prefix, os.path.relpath(full, rdir)).replace(os.sep, "/")
                files.append((rel, full))

    if not files:
        return None, 0, []

    files.sort(key=lambda x: x[0])
    h = hashlib.sha256()
    for rel, full in files:
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        try:
            with open(full, "rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
        except OSError:
            continue
        h.update(b"\0")

    return h.hexdigest(), len(files), [p for p, _ in roots_to_scan]


def compute_so_sha256(fso_path: str) -> dict[str, str]:
    """Compute SHA256 for every compiled shared library (``.so`` / ``.so.*``) under ``fso_path``.

    Covers ``_C*.so``, ``_nvrtc/*.so*``, ``_lib/libfso_kernels_*.so*``, etc.
    """
    abs_p = os.path.abspath(fso_path)
    if os.path.basename(abs_p) == "python":
        pkg_dir = os.path.join(abs_p, "fish_scales_ops")
    elif os.path.basename(abs_p) == "fish_scales_ops":
        pkg_dir = abs_p
    else:
        pkg_dir = os.path.join(abs_p, "python", "fish_scales_ops")
        if not os.path.isdir(pkg_dir):
            pkg_dir = os.path.join(abs_p, "fish_scales_ops")
    if not os.path.isdir(pkg_dir):
        return {}

    found: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(pkg_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in {"__pycache__", ".git"})
        for fn in sorted(filenames):
            if fn.endswith(".so") or ".so." in fn:
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, pkg_dir).replace(os.sep, "/")
                found.append((rel, full))

    out: dict[str, str] = {}
    for rel, full in sorted(found):
        h = hashlib.sha256()
        try:
            with open(full, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
            out[rel] = h.hexdigest()
        except OSError:
            continue
    return out


def collect_fso_build_info(fso_module) -> Any:
    """Safely invoke ``fso.build_info()`` if present and return JSON-serializable info."""
    fn = getattr(fso_module, "build_info", None)
    if not callable(fn):
        return None
    try:
        info = fn()
        if isinstance(info, (dict, list, str, int, float, bool)) or info is None:
            return info
        return str(info)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}


def resolve_provenance(fso_path: str) -> dict[str, Any]:
    """Resolve full provenance (git commit, source-tree SHA256, and .so SHA256s) for ``fso_path``."""
    abs_p = os.path.abspath(fso_path)
    git_root = _find_git_root(abs_p)
    ginfo = _git_info(git_root) if git_root else {
        "git_root": None,
        "git_commit": None,
        "git_commit_short": None,
        "git_branch": None,
        "git_dirty": None,
    }
    sha, n_files, scanned = compute_source_tree_sha256(abs_p)
    so_hashes = compute_so_sha256(abs_p)
    fso_commit = ginfo["git_commit"] if ginfo["git_commit"] else (f"src_sha256:{sha}" if sha else None)
    return {
        "fso_path": abs_p,
        "fso_commit": fso_commit,
        **ginfo,
        "source_tree_sha256": sha,
        "source_tree_sha256_short": sha[:16] if sha else None,
        "source_file_count": n_files,
        "source_roots_scanned": scanned,
        "so_sha256": so_hashes,
    }


def _read_proc_cmdline_and_ppid(pid: int) -> tuple[str | None, int | None]:
    cmd = None
    ppid = None
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        pass
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as f:
            stat = f.read()
        rp = stat.rfind(")")
        if rp != -1:
            fields = stat[rp + 2:].split()
            if len(fields) >= 2:
                ppid = int(fields[1])
    except (OSError, ValueError):
        pass
    return cmd, ppid


def detect_flock_context(machine: str | None = None) -> dict[str, Any]:
    """Detect GPU lock wrapper / flock context from env and ancestor /proc cmdlines."""
    lock_env = (
        os.environ.get("FSO_LOCK_WRAPPER")
        or os.environ.get("GPULOCK_HELD")
        or os.environ.get("FSO_FLOCK_FILE")
        or os.environ.get("GPU_LOCK_FILE")
        or os.environ.get("FLOCK_LOCKFILE")
    )
    flock_used = bool(lock_env)
    detected_wrapper = os.environ.get("FSO_LOCK_WRAPPER") or (
        f"GPULOCK_HELD={os.environ['GPULOCK_HELD']}" if os.environ.get("GPULOCK_HELD") else None
    )
    parent_cmd = None
    ancestors: list[str] = []

    pid = os.getppid()
    for depth in range(16):
        if pid is None or pid <= 1:
            break
        cmd, next_ppid = _read_proc_cmdline_and_ppid(pid)
        if depth == 0:
            parent_cmd = cmd[:300] if cmd else None
        if cmd:
            ancestors.append(cmd[:300])
            low = cmd.lower()
            if "flock" in low or "gpulock" in low:
                flock_used = True
                if not detected_wrapper:
                    detected_wrapper = cmd[:300]
        if next_ppid == pid:
            break
        pid = next_ppid

    expected_wrappers = {
        "b300": "flock /home/locks/gpu.lock",
        "5090": '~/bin/gpulock "<who>: <what>" --gpus <idx> --',
        "h200": "flock ~/fso-work/h200_gpu.lock (plus nvidia-smi --query-compute-apps check)",
    }
    return {
        "flock_used": flock_used,
        "lock_wrapper": detected_wrapper or lock_env,
        "expected_lock_wrapper": expected_wrappers.get(machine) if machine else None,
        "lock_file_env": lock_env,
        "parent_cmdline": parent_cmd,
    }


def full_cmdline() -> str:
    """Return shell-quoted full command line of the current process."""
    return " ".join(shlex.quote(a) for a in sys.argv)


# ---------------------------------------------------------------------------
# Static GPU specs, Student-t CI95, Roofline & Pointwise Verdict (pure Python)
# ---------------------------------------------------------------------------
GPU_SPECS_STATIC: dict[str, dict[str, Any]] = {
    "h200": {
        "arch": "sm_90a",
        "name": "NVIDIA H200 SXM",
        "sm_major": 9,
        "sm_minor": 0,
        "sm_count": 132,
        "boost_clk_mhz": 1980.0,
        "peak_fp8_tflops": 1979.0,
        "peak_bf16_tflops": 989.0,
        "peak_dram_gbps": 4800.0,
        "l2_bytes": 50 * MIB,
    },
    "b300": {
        "arch": "sm_103a",
        "name": "NVIDIA B300 SXM6",
        "sm_major": 10,
        "sm_minor": 3,
        "sm_count": 148,
        "boost_clk_mhz": 2032.0,
        "peak_fp8_tflops": 4927.3,
        "peak_bf16_tflops": 2463.65,
        "peak_dram_gbps": 8000.0,
        "l2_bytes": int(126.5 * MIB),
    },
    "b200": {
        "arch": "sm_100a",
        "name": "NVIDIA B200 SXM",
        "sm_major": 10,
        "sm_minor": 0,
        "sm_count": 148,
        "boost_clk_mhz": 1837.0,
        "peak_fp8_tflops": 4454.5,
        "peak_bf16_tflops": 2227.2,
        "peak_dram_gbps": 8000.0,
        "l2_bytes": 126 * MIB,
    },
    "5090": {
        "arch": "sm_120a",
        "name": "NVIDIA GeForce RTX 5090",
        "sm_major": 12,
        "sm_minor": 0,
        "sm_count": 170,
        "boost_clk_mhz": 2407.0,
        "peak_fp8_tflops": 838.0,
        "peak_bf16_tflops": 209.5,
        "peak_dram_gbps": 1792.0,
        "l2_bytes": 96 * MIB,
    },
}

_T_CRIT_95: dict[int, float] = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
    25: 2.0595, 30: 2.0423,
}


def get_static_gpu_spec(key: str | int) -> dict[str, Any]:
    """Return static datasheet GPU spec without importing torch."""
    s = str(key).lower().strip()
    if s in ("h200", "sm90", "sm_90", "sm_90a", "90"):
        return dict(GPU_SPECS_STATIC["h200"])
    if s in ("b300", "sm103", "sm_103", "sm_103a", "103", "sm100", "sm_100", "100"):
        return dict(GPU_SPECS_STATIC["b300"])
    if s in ("b200", "sm_100a"):
        return dict(GPU_SPECS_STATIC["b200"])
    if s in ("5090", "rtx5090", "sm120", "sm_120", "sm_120a", "120"):
        return dict(GPU_SPECS_STATIC["5090"])
    return dict(GPU_SPECS_STATIC["5090"])


def compute_ci95(samples: list[float]) -> dict[str, Any]:
    """Compute median, mean, sample std, and two-tailed 95% Student-t CI."""
    vals = [float(x) for x in samples if isinstance(x, (int, float)) and math.isfinite(x)]
    n = len(vals)
    if n == 0:
        return {"n": 0, "median": None, "mean": None, "std": None, "ci95_lo": None, "ci95_hi": None, "ci95_half": None, "min": None, "max": None}
    med = float(statistics.median(vals))
    mean = float(statistics.fmean(vals))
    if n == 1:
        return {
            "n": 1,
            "median": round(med, 4),
            "mean": round(mean, 4),
            "std": 0.0,
            "ci95_lo": round(med, 4),
            "ci95_hi": round(med, 4),
            "ci95_half": 0.0,
            "min": round(vals[0], 4),
            "max": round(vals[0], 4),
        }
    std = float(statistics.stdev(vals))
    df = n - 1
    if df in _T_CRIT_95:
        t_crit = _T_CRIT_95[df]
    elif df < 25:
        t_crit = _T_CRIT_95[20]
    elif df < 30:
        t_crit = _T_CRIT_95[25]
    else:
        t_crit = 1.96
    half = t_crit * std / math.sqrt(n)
    return {
        "n": n,
        "median": round(med, 4),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_lo": round(mean - half, 4),
        "ci95_hi": round(mean + half, 4),
        "ci95_half": round(half, 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


# ---------------------------------------------------------------------------
# Physical sanity & MBU helpers (pure Python, no torch)
# ---------------------------------------------------------------------------
def check_cold_l2_metrics(
    gbps: float | None,
    cold_bytes: int,
    l2_bytes: int,
    copy_floor_gbps: float | None,
    peak_dram_gbps: float | None,
) -> dict[str, Any]:
    """Compute ``l2_hot``, ``mbu_copy_floor_pct``, ``mbu_spec_pct``, and physical sanity flags.

    Invariant:
      - ``l2_hot = (l2_bytes > 0 and cold_bytes < 2 * l2_bytes)``
      - Whenever ``l2_hot`` is True, ``mbu_copy_floor_pct`` and ``mbu_spec_pct`` are strictly ``None``.
      - Whenever ``not l2_hot`` and ``gbps > copy_floor_gbps``, ``sanity_alarm = True``
        so impossible >100% copy-floor numbers never pass silently as valid Cold-L2.
    """
    l2_hot = bool(l2_bytes > 0 and cold_bytes < 2 * l2_bytes)
    if l2_hot or gbps is None or not math.isfinite(gbps) or gbps <= 0.0:
        return {
            "l2_hot": l2_hot,
            "mbu_copy_floor_pct": None,
            "mbu_spec_pct": None,
            "physical_sanity_ok": not l2_hot,
            "sanity_alarm": False,
            "sanity_reason": "l2_hot (cold_bytes < 2 * l2_bytes)" if l2_hot else None,
        }
    mbu_cf = round(100.0 * gbps / copy_floor_gbps, 2) if (copy_floor_gbps and copy_floor_gbps > 0) else None
    mbu_sp = round(100.0 * gbps / peak_dram_gbps, 2) if (peak_dram_gbps and peak_dram_gbps > 0) else None
    reasons = []
    if mbu_cf is not None and mbu_cf > 100.0:
        reasons.append(f"gbps ({gbps:.1f}) > copy_floor_gbps ({copy_floor_gbps:.1f}) [{mbu_cf:.1f}%]")
    if mbu_sp is not None and mbu_sp > 100.0:
        reasons.append(f"gbps ({gbps:.1f}) > peak_dram_gbps ({peak_dram_gbps:.1f}) [{mbu_sp:.1f}%]")
    alarm = bool(reasons)
    return {
        "l2_hot": False,
        "mbu_copy_floor_pct": mbu_cf,
        "mbu_spec_pct": mbu_sp,
        "physical_sanity_ok": not alarm,
        "sanity_alarm": alarm,
        "sanity_reason": "; ".join(reasons) if reasons else None,
    }


def evaluate_roofline(
    us: float | None,
    *,
    flops: float = 0.0,
    io_bytes: float = 0.0,
    peak_tflops: float | None = None,
    boost_clk_mhz: float | None = None,
    live_sm_mhz: float | None = None,
    copy_floor_gbps: float | None = None,
    peak_dram_gbps: float | None = None,
    empty_graph_floor_us: float | None = None,
    cold_bytes: int = 0,
    l2_bytes: int = 0,
    ref_best_us: float | None = None,
    regime_override: str | None = None,
) -> dict[str, Any]:
    """Evaluate hardware roofline and acceptance metrics per V2_POINTWISE_CONTRACT.md.

    CRITICAL INVARIANTS:
      - NEVER uses ``mfu_live_pct`` or ``live_sm_mhz`` for acceptance.
      - Compute-bound acceptance uses nominal datasheet ``mfu_boost_pct >= 75%``
        OR same-session ``cuBLASLt`` / ``DeepGEMM`` ``ref_best_pct >= 95%``.
      - ``mfu_live_pct`` and ``live_sm_mhz`` are emitted strictly as diagnostic telemetry.
      - Memory-bound acceptance uses ``mbu_copy_floor_pct >= 85%`` AND strictly ``<= 100%``
        (``mbu_copy_floor_pct = None`` if ``l2_hot``; ``sanity_alarm = True`` if ``> 100%``).
      - Launch-bound small-M acceptance uses ``us <= empty_graph_floor_us + 1.0``.
    """
    valid_us = isinstance(us, (int, float)) and math.isfinite(us) and us > 0.0
    gbps = (float(io_bytes) / (float(us) * 1e3)) if (valid_us and io_bytes > 0) else None
    tflops = (float(flops) / (float(us) * 1e6)) if (valid_us and flops > 0) else None

    sanity = check_cold_l2_metrics(gbps, int(cold_bytes), int(l2_bytes), copy_floor_gbps, peak_dram_gbps)

    # Nominal datasheet peak MFU (used for compute-bound acceptance)
    mfu_boost_pct = (
        round(100.0 * tflops / float(peak_tflops), 2)
        if (tflops is not None and peak_tflops and peak_tflops > 0)
        else None
    )
    # Same-session cuBLASLt / DeepGEMM reference attainment (used for compute-bound acceptance)
    ref_best_pct = (
        round(100.0 * float(ref_best_us) / float(us), 2)
        if (valid_us and ref_best_us is not None and ref_best_us > 0)
        else None
    )
    # Diagnostic ONLY: live-clock MFU (NEVER used for acceptance!)
    mfu_live_pct = None
    if (
        tflops is not None
        and peak_tflops
        and peak_tflops > 0
        and live_sm_mhz
        and live_sm_mhz > 0
        and boost_clk_mhz
        and boost_clk_mhz > 0
    ):
        live_peak_tf = float(peak_tflops) * (float(live_sm_mhz) / float(boost_clk_mhz))
        if live_peak_tf > 0:
            mfu_live_pct = round(100.0 * tflops / live_peak_tf, 2)

    # Theoretical physical floors (strictly nominal peak & copy floor, never live clock)
    eff_bw_floor = (
        float(copy_floor_gbps)
        if (copy_floor_gbps and copy_floor_gbps > 0)
        else (float(peak_dram_gbps) if (peak_dram_gbps and peak_dram_gbps > 0) else 0.0)
    )
    mem_floor_us = (float(io_bytes) / (eff_bw_floor * 1e3)) if (io_bytes > 0 and eff_bw_floor > 0) else 0.0
    cmp_floor_us = (float(flops) / (float(peak_tflops) * 1e6)) if (flops > 0 and peak_tflops and peak_tflops > 0) else 0.0
    launch_floor_us = (
        float(empty_graph_floor_us)
        if (empty_graph_floor_us is not None and empty_graph_floor_us > 0)
        else 0.0
    )
    launch_budget_us = (launch_floor_us + 1.0) if (empty_graph_floor_us is not None and empty_graph_floor_us > 0) else None

    if regime_override in ("memory", "compute", "launch"):
        regime = regime_override
    else:
        if launch_floor_us > 0.0 and max(mem_floor_us, cmp_floor_us) <= launch_floor_us:
            regime = "launch"
        elif cmp_floor_us > mem_floor_us and cmp_floor_us > 0.0:
            regime = "compute"
        elif mem_floor_us > 0.0:
            regime = "memory"
        elif launch_floor_us > 0.0:
            regime = "launch"
        else:
            regime = "compute" if flops > 0 else "memory"

    theoretical_floor_us = max(mem_floor_us, cmp_floor_us, launch_floor_us)

    acceptance_roofline_pct: float | None = None
    acceptance_roofline_metric: str = ""
    roofline_pass: bool | None = None

    if regime == "memory":
        acceptance_roofline_metric = "mbu_copy_floor_pct"
        if sanity["l2_hot"] or sanity["sanity_alarm"]:
            acceptance_roofline_pct = None
            roofline_pass = False
        elif sanity["mbu_copy_floor_pct"] is not None:
            acceptance_roofline_pct = sanity["mbu_copy_floor_pct"]
            roofline_pass = 85.0 <= float(acceptance_roofline_pct) <= 100.0
        elif sanity["mbu_spec_pct"] is not None:
            # Offline fallback when same-session copy_floor_gbps was not recorded in legacy JSONL
            acceptance_roofline_metric = "mbu_spec_pct_fallback"
            acceptance_roofline_pct = sanity["mbu_spec_pct"]
            roofline_pass = 85.0 <= float(acceptance_roofline_pct) <= 100.0
    elif regime == "compute":
        mfu_ok = mfu_boost_pct is not None and mfu_boost_pct >= 75.0
        ref_ok = ref_best_pct is not None and ref_best_pct >= 95.0
        if ref_best_pct is not None and (mfu_boost_pct is None or ref_best_pct >= mfu_boost_pct):
            acceptance_roofline_pct = ref_best_pct
            acceptance_roofline_metric = "ref_best_pct"
        else:
            acceptance_roofline_pct = mfu_boost_pct
            acceptance_roofline_metric = "mfu_boost_pct"
        if mfu_boost_pct is not None or ref_best_pct is not None:
            roofline_pass = bool(mfu_ok or ref_ok)
    else:  # launch
        acceptance_roofline_metric = "launch_budget_pct"
        if valid_us and launch_budget_us is not None:
            acceptance_roofline_pct = round(100.0 * launch_budget_us / float(us), 2)
            roofline_pass = float(us) <= launch_budget_us

    return {
        "regime": regime,
        "gbps": round(gbps, 2) if gbps is not None else None,
        "tflops": round(tflops, 2) if tflops is not None else None,
        "mem_floor_us": round(mem_floor_us, 4),
        "cmp_floor_us": round(cmp_floor_us, 4),
        "empty_graph_floor_us": round(launch_floor_us, 4) if launch_floor_us > 0 else None,
        "theoretical_floor_us": round(theoretical_floor_us, 4) if theoretical_floor_us > 0 else None,
        "mfu_boost_pct": mfu_boost_pct,
        "ref_best_us": round(float(ref_best_us), 4) if (ref_best_us is not None and ref_best_us > 0) else None,
        "ref_best_pct": ref_best_pct,
        "mfu_live_pct": mfu_live_pct,
        "live_sm_mhz": live_sm_mhz,
        "acceptance_roofline_pct": acceptance_roofline_pct,
        "acceptance_roofline_metric": acceptance_roofline_metric,
        "roofline_pass": roofline_pass,
        **sanity,
    }


def evaluate_pointwise_verdict(
    t030_us: float | None,
    tv2_us: float | None,
    *,
    t030_ci95: tuple[float, float] | None = None,
    tv2_ci95: tuple[float, float] | None = None,
    acceptance_roofline_pct: float | None = None,
    regime: str = "memory",
    l2_hot: bool = False,
    physical_sanity_ok: bool = True,
    sanity_alarm: bool = False,
) -> dict[str, Any]:
    """Strict pointwise verdict per V2_POINTWISE_CONTRACT.md.

    Rules:
      1. Any memory-bound row with ``l2_hot`` or ``sanity_alarm`` (>100% copy floor)
         is physically invalid -> ``FAIL`` (``invalid_measurement=True``).
      2. ``T(V2) <= T(0.3.0)`` -> ``PASS``.
      3. ``T(V2) > T(0.3.0)`` within ``+2%`` WITH overlapping 95% CIs counts as ``TIE``
         ONLY IF ``acceptance_roofline_pct >= 90%``; otherwise ``FAIL``.
    """
    if (
        not isinstance(t030_us, (int, float))
        or not isinstance(tv2_us, (int, float))
        or not math.isfinite(t030_us)
        or not math.isfinite(tv2_us)
        or t030_us <= 0.0
        or tv2_us <= 0.0
    ):
        return {
            "speedup": None,
            "delta_pct": None,
            "ci_overlap": False,
            "invalid_measurement": False,
            "verdict": "ERROR",
            "verdict_reason": "missing_or_invalid_timing",
        }

    speedup = float(t030_us) / float(tv2_us)
    delta_pct = 100.0 * (float(tv2_us) - float(t030_us)) / float(t030_us)
    ci_overlap = False
    if (
        t030_ci95 is not None
        and tv2_ci95 is not None
        and t030_ci95[0] is not None
        and t030_ci95[1] is not None
        and tv2_ci95[0] is not None
        and tv2_ci95[1] is not None
    ):
        ci_overlap = (float(tv2_ci95[0]) <= float(t030_ci95[1])) and (float(t030_ci95[0]) <= float(tv2_ci95[1]))

    if sanity_alarm or (regime == "memory" and (l2_hot or not physical_sanity_ok)):
        return {
            "speedup": round(speedup, 4),
            "delta_pct": round(delta_pct, 2),
            "ci_overlap": ci_overlap,
            "invalid_measurement": True,
            "verdict": "FAIL",
            "verdict_reason": "sanity_alarm_gt_100pct_copy_floor" if sanity_alarm else "invalid_l2_hot_memory_bound",
        }

    if float(tv2_us) <= float(t030_us):
        return {
            "speedup": round(speedup, 4),
            "delta_pct": round(delta_pct, 2),
            "ci_overlap": ci_overlap,
            "invalid_measurement": False,
            "verdict": "PASS",
            "verdict_reason": "v2_le_030",
        }

    # V2 > 0.3.0: TIE allowed ONLY IF within +2%, overlapping CI, AND acceptance_roofline_pct >= 90%
    if delta_pct <= 2.0:
        if not ci_overlap:
            reason = "within_2pct_no_ci_overlap"
        elif acceptance_roofline_pct is None or float(acceptance_roofline_pct) < 90.0:
            reason = "within_2pct_roofline_lt_90pct"
        else:
            return {
                "speedup": round(speedup, 4),
                "delta_pct": round(delta_pct, 2),
                "ci_overlap": True,
                "invalid_measurement": False,
                "verdict": "TIE",
                "verdict_reason": "within_2pct_ci_overlap_roofline_ge_90pct",
            }
        return {
            "speedup": round(speedup, 4),
            "delta_pct": round(delta_pct, 2),
            "ci_overlap": ci_overlap,
            "invalid_measurement": False,
            "verdict": "FAIL",
            "verdict_reason": reason,
        }

    return {
        "speedup": round(speedup, 4),
        "delta_pct": round(delta_pct, 2),
        "ci_overlap": ci_overlap,
        "invalid_measurement": False,
        "verdict": "FAIL",
        "verdict_reason": "regression_gt_2pct",
    }


def verify_distinct_output_ptrs(fn_list) -> bool:
    """Verify that retaining outputs of ``[f() for f in fn_list]`` yields distinct GPU addresses."""
    import torch

    def _first_tensor(obj):
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, (tuple, list)):
            for x in obj:
                t = _first_tensor(x)
                if t is not None:
                    return t
        return None

    outs = [f() for f in fn_list]
    try:
        ptrs = set()
        for o in outs:
            t = _first_tensor(o)
            if t is not None and t.numel() > 0:
                ptrs.add(int(t.data_ptr()))
        return len(ptrs) == len(fn_list)
    finally:
        del outs


# ---------------------------------------------------------------------------
# GPU-side wrappers (import torch / tests.utils.bench ONLY when called in worker/probe)
# ---------------------------------------------------------------------------
def get_gpu_spec(device=None):
    tb = _import_tests_bench()
    if tb is not None:
        return tb.get_gpu_spec(device=device)
    import torch

    props = torch.cuda.get_device_properties(0 if device is None else device)
    major, minor = torch.cuda.get_device_capability(0 if device is None else device)
    defaults = {
        12: (2407.0, 838.0, 209.5, 1792.0, 96 * MIB),
        10: (2032.0, 4927.3, 2463.65, 8000.0, int(126.5 * MIB)),
        9: (1980.0, 1979.0, 989.0, 4800.0, 50 * MIB),
    }.get(major, (1800.0, 1000.0, 500.0, 2000.0, 64 * MIB))
    from types import SimpleNamespace

    return SimpleNamespace(
        arch=f"sm_{major}{minor}",
        name=str(props.name),
        sm_major=int(major),
        sm_minor=int(minor),
        sm_count=int(props.multi_processor_count),
        boost_clk_mhz=defaults[0],
        peak_fp8_tflops=defaults[1],
        peak_bf16_tflops=defaults[2],
        peak_dram_gbps=defaults[3],
        l2_bytes=int(getattr(props, "L2_cache_size", 0) or defaults[4]),
    )


def compute_cold_rotations(
    unit_bytes: int,
    l2_bytes: int,
    target_mult: float = 3.0,
    min_mult: float = 2.0,
    max_r: int = 256,
    *,
    full_copy_bytes: int | None = None,
    vram_budget_bytes: int | None = None,
    min_graph_calls: int = 1,
) -> int:
    tb = _import_tests_bench()
    if tb is not None:
        r = min(
            int(max_r),
            int(
                tb.compute_cold_rotations(
                    unit_bytes,
                    l2_bytes,
                    target_mult=target_mult,
                    min_mult=min_mult,
                    max_r=max_r,
                    full_copy_bytes=full_copy_bytes,
                    vram_budget_bytes=vram_budget_bytes,
                )
            ),
        )
    else:
        unit = max(int(unit_bytes), 1)
        l2 = max(int(l2_bytes), 1)
        r = max(2, min(int(max_r), int(math.ceil(float(target_mult) * l2 / unit))))
        if full_copy_bytes and vram_budget_bytes and full_copy_bytes > 0:
            cap = max(1, int(vram_budget_bytes // int(full_copy_bytes)))
            r = max(1, min(r, cap))

    if min_graph_calls > 1:
        cap = int(max_r)
        if full_copy_bytes and vram_budget_bytes and full_copy_bytes > 0:
            cap = min(cap, max(1, int(vram_budget_bytes // int(full_copy_bytes))))
        r = max(r, min(int(min_graph_calls), cap))
    return max(1, r)


def clone_preserve_layout(t):
    tb = _import_tests_bench()
    if tb is not None:
        return tb.clone_preserve_layout(t)
    import torch

    out = torch.empty_strided(tuple(t.shape), tuple(t.stride()), dtype=t.dtype, device=t.device)
    out.copy_(t)
    return out


def measure_copy_floor_gbps(device=None, min_bytes: int = 512 * MIB) -> float:
    tb = _import_tests_bench()
    if tb is not None:
        return float(tb.measure_copy_floor_gbps(device=device, min_bytes=min_bytes))
    import torch

    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    buf_bytes = min(int(min_bytes), max(256 * MIB, int(free_bytes * 0.25)))
    n_elems = buf_bytes // 4
    actual_bytes = n_elems * 4
    src = torch.empty((n_elems,), dtype=torch.float32, device=dev).uniform_()
    dst = torch.empty_like(src)
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    times_s = []
    with torch.cuda.stream(s):
        for _ in range(5):
            dst.copy_(src)
        s.synchronize()
        for _ in range(9):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s)
            dst.copy_(src)
            e1.record(s)
            e1.synchronize()
            times_s.append(e0.elapsed_time(e1) * 1e-3)
    torch.cuda.current_stream(dev).wait_stream(s)
    del src, dst
    torch.cuda.empty_cache()
    return (2.0 * actual_bytes / 1e9) / statistics.median(times_s)


def measure_empty_graph_launch_floor_us(
    device=None, n_calls: int = 64, iters: int = 200, repeats: int = 3
) -> dict[str, float]:
    """Measure same-session CUDA Graph replay floor:
    - ``single_call_graph_us``: 1 minimal zero-work node per graph replay
    - ``multi_call_per_node_us``: ``n_calls`` back-to-back minimal nodes in 1 graph / ``n_calls``
    """
    import torch

    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    buf = torch.zeros((1,), dtype=torch.int32, device=dev)
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))

    def _measure(node_count: int) -> float:
        with torch.cuda.stream(s):
            for _ in range(5):
                buf.add_(1)
            s.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                for _ in range(node_count):
                    buf.add_(1)
            s.synchronize()
            for _ in range(5):
                g.replay()
            s.synchronize()
            samples = []
            for _ in range(repeats):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record(s)
                for _ in range(iters):
                    g.replay()
                e1.record(s)
                e1.synchronize()
                samples.append((float(e0.elapsed_time(e1)) * 1000.0) / (iters * node_count))
        return round(float(statistics.median(samples)), 4)

    single_us = _measure(1)
    multi_us = _measure(n_calls)
    torch.cuda.current_stream(dev).wait_stream(s)
    del buf
    return {
        "single_call_graph_us": single_us,
        "multi_call_per_node_us": multi_us,
        "n_calls": int(n_calls),
    }


def time_cudagraph(
    fns,
    *,
    warmup_eager: int = 5,
    warmup_graph: int = 3,
    iters: int = 50,
    rounds: int = 3,
    before_round_fn=None,
    mutate_verify_fn=None,
    cold_bytes: int = 0,
    l2_bytes: int = 0,
    sample_telemetry: bool = True,
    device=None,
):
    tb = _import_tests_bench()
    if tb is not None:
        return tb.time_cudagraph(
            fns,
            warmup_eager=warmup_eager,
            warmup_graph=warmup_graph,
            iters=iters,
            rounds=rounds,
            before_round_fn=before_round_fn,
            mutate_verify_fn=mutate_verify_fn,
            cold_bytes=cold_bytes,
            l2_bytes=l2_bytes,
            sample_telemetry=sample_telemetry,
            device=device,
        )
    # Standalone fallback implementing exact same stream-confined protocol + outs_holder
    import torch
    from types import SimpleNamespace

    fn_list = [fns] if callable(fns) else list(fns)
    rotations = len(fn_list)
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    rounds_us: list[float] = []
    outs_holder: list[Any] = []
    replay_ok = None
    with torch.cuda.stream(s):
        for _ in range(warmup_eager):
            for f in fn_list:
                _ = f()
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            outs_holder = [f() for f in fn_list]
        s.synchronize()
        for _ in range(warmup_graph):
            g.replay()
        s.synchronize()
        for _ in range(rounds):
            if before_round_fn is not None:
                before_round_fn()
                s.synchronize()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s)
            for _ in range(iters):
                g.replay()
            e1.record(s)
            e1.synchronize()
            rounds_us.append(round((float(e0.elapsed_time(e1)) * 1000.0) / (iters * rotations), 4))
        if mutate_verify_fn is not None:
            def _first_t(obj):
                if isinstance(obj, torch.Tensor):
                    return obj
                if isinstance(obj, (tuple, list)):
                    for x in obj:
                        t = _first_t(x)
                        if t is not None:
                            return t
                return None

            pre = [_first_t(o).clone() for o in outs_holder]
            mutate_verify_fn()
            g.replay()
            s.synchronize()
            post = [_first_t(o).clone() for o in outs_holder]
            p0, q0 = pre[0].contiguous(), post[0].contiguous()
            it = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[p0.element_size()]
            if torch.equal(p0.view(it), q0.view(it)):
                raise AssertionError("CUDA Graph replay verification failed: output unchanged after mutation")
            replay_ok = True
    torch.cuda.current_stream(dev).wait_stream(s)
    l2_hot = bool(l2_bytes > 0 and cold_bytes < 2 * l2_bytes)
    return SimpleNamespace(
        us=round(float(statistics.median(rounds_us)), 4),
        rounds_us=rounds_us,
        rotations=rotations,
        cold_bytes=int(cold_bytes),
        l2_bytes=int(l2_bytes),
        l2_hot=l2_hot,
        telemetry=SimpleNamespace(sm_mhz=None, max_sm_mhz=None, power_w=None, power_limit_w=None, temp_c=None, num_samples=0),
        replay_ok=replay_ok,
        replay_error=None,
    )
