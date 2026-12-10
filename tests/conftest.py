"""Root pytest configuration for fish-scales-ops V2.

- Adds ``--fso-030-path`` and ``--run-perf`` CLI options.
- Skips ``@pytest.mark.perf`` unless ``--run-perf`` or ``-m perf`` is passed.
- Automatically skips ``@pytest.mark.sm90``, ``@pytest.mark.sm100``, ``@pytest.mark.sm120``,
  and ``@pytest.mark.multi_gpu`` when current hardware does not match (CPU-only machines
  execute ``tests/cpu/`` cleanly with zero failures).
- Exposes session fixtures ``fso_030_path`` and ``fso_030_session``.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Iterator

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parent
_PYTHON_DIR = _REPO_ROOT / "python"

# Always prepend this worktree's `python/` ahead of site-packages so pytest never imports
# a stale installed wheel or editable checkout from another worktree.
for _p in (str(_REPO_ROOT), str(_PYTHON_DIR)):
    while _p in sys.path:
        sys.path.remove(_p)
if _REPO_ROOT.is_dir():
    sys.path.insert(0, str(_REPO_ROOT))
if _PYTHON_DIR.is_dir():
    sys.path.insert(0, str(_PYTHON_DIR))

from tests.utils.arch import (  # noqa: E402
    current_arch_label,
    current_sm_major,
    gpu_count,
    is_exclusive_process_gpu,
)
from tests.utils.subproc_030 import Fso030Session, resolve_fso_030_path  # noqa: E402

_ARCH_MARKER_TO_MAJOR = {
    "sm90": 9,
    "sm100": 10,
    "sm120": 12,
}


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("fish_scales_ops")
    group.addoption(
        "--fso-030-path",
        action="store",
        default=None,
        help=(
            "Path to fish-scales-ops 0.3.0 python/ directory for differential parity/perf tests "
            "(auto-detects from FSO_030_PATH, ~/fso-030-kit/python, or ~/fish-scales-ops/python)."
        ),
    )
    group.addoption(
        "--run-perf",
        action="store_true",
        default=False,
        help="Include @pytest.mark.perf benchmark tests (excluded by default).",
    )


def _perf_explicitly_selected(config: pytest.Config) -> bool:
    if bool(config.getoption("--run-perf", default=False)):
        return True
    markexpr = (config.getoption("-m", default="") or "").strip()
    if not markexpr:
        return False
    # True when `perf` appears as a marker token not immediately negated by `not perf`.
    return bool(re.search(r"(?<!not\s)\bperf\b", markexpr))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    run_perf = _perf_explicitly_selected(config)
    sm = current_sm_major()
    arch_lbl = current_arch_label()
    ngpu = gpu_count()

    skip_perf = pytest.mark.skip(reason="Perf benchmarks skipped by default; pass -m perf or --run-perf")
    skip_multi = pytest.mark.skip(reason=f"Requires >= 2 CUDA GPUs, found {ngpu}")

    for item in items:
        if not run_perf and item.get_closest_marker("perf") is not None:
            item.add_marker(skip_perf)

        allowed_majors = {
            major
            for mark_name, major in _ARCH_MARKER_TO_MAJOR.items()
            if item.get_closest_marker(mark_name) is not None
        }
        if allowed_majors and sm not in allowed_majors:
            wanted = "/".join(f"sm_{m}x" for m in sorted(allowed_majors))
            item.add_marker(pytest.mark.skip(reason=f"Requires {wanted}, found {arch_lbl}"))

        if item.get_closest_marker("multi_gpu") is not None and ngpu < 2:
            item.add_marker(skip_multi)

    # On Exclusive_Process GPUs (e.g. B300), execute CPU tests and subprocess-isolated
    # tests (ref_030 + direct CUDA-Graph child tests) BEFORE any in-process GPU test
    # initializes the parent's exclusive CUDA context.
    if is_exclusive_process_gpu():
        def _exclusive_order(item: pytest.Item) -> int:
            if item.get_closest_marker("cpu") is not None:
                return 0
            if item.get_closest_marker("ref_030") is not None or "cudagraph" in item.name:
                return 1
            return 2

        items.sort(key=_exclusive_order)


@pytest.fixture(scope="session")
def fso_030_path(request: pytest.FixtureRequest) -> str | None:
    """Session fixture returning resolved path to ``fish-scales-ops`` 0.3.0 ``python/``, or ``None``."""
    explicit = request.config.getoption("--fso-030-path")
    return resolve_fso_030_path(explicit)


@pytest.fixture(scope="session")
def fso_030_session(fso_030_path: str | None) -> Iterator[Fso030Session]:
    """Session fixture reusing an isolated 0.3.0 worker (sequential one-shot on Exclusive_Process GPUs)."""
    if fso_030_path is None:
        pytest.skip("fish-scales-ops 0.3.0 path not found (set FSO_030_PATH or --fso-030-path)")
    with Fso030Session(fso_030_path, exclusive_mode=is_exclusive_process_gpu()) as sess:
        yield sess
