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
import statistics
import subprocess
import sys
from typing import Any


BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)
MIB = 1024 * 1024

_SOURCE_EXTS = (".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc", ".c")
_EXCLUDE_DIRS = {"__pycache__", "_nvrtc", "build", ".git", ".pytest_cache", "dist", "egg-info"}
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
def _find_git_root(start_dir: str, max_up: int = 4) -> str | None:
    cur = os.path.abspath(start_dir)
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
                if fn.endswith(_EXCLUDE_EXTS):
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
        or os.environ.get("FSO_FLOCK_FILE")
        or os.environ.get("GPU_LOCK_FILE")
        or os.environ.get("FLOCK_LOCKFILE")
    )
    flock_used = bool(lock_env)
    detected_wrapper = os.environ.get("FSO_LOCK_WRAPPER")
    parent_cmd = None
    ancestors: list[str] = []

    pid = os.getppid()
    for depth in range(6):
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
        r = int(
            tb.compute_cold_rotations(
                unit_bytes,
                l2_bytes,
                target_mult=target_mult,
                min_mult=min_mult,
                max_r=max_r,
                full_copy_bytes=full_copy_bytes,
                vram_budget_bytes=vram_budget_bytes,
            )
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
            pre = [o.clone() if isinstance(o, torch.Tensor) else o[0].clone() for o in outs_holder]
            mutate_verify_fn()
            g.replay()
            s.synchronize()
            post = [o.clone() if isinstance(o, torch.Tensor) else o[0].clone() for o in outs_holder]
            if torch.equal(pre[0].view(torch.uint8), post[0].view(torch.uint8)):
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
