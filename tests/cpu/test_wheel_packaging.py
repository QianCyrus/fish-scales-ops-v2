"""CPU-only tests for P0-2 wheel packaging, platform tags, out-of-tree venv install, and loader `sm_version`."""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import sysconfig
import tomllib
import venv
import zipfile
from types import SimpleNamespace

import pytest

from fish_scales_ops import _arch
from fish_scales_ops._core import device_ctx, loader

pytestmark = pytest.mark.cpu

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_PY_ROOT = _REPO_ROOT / "python"
_PKG_ROOT = _PY_ROOT / "fish_scales_ops"


def test_pyproject_packages_matches_all_subpackages_including_moe_shared() -> None:
    pyproject = tomllib.loads((_PY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = set(pyproject["tool"]["setuptools"]["packages"])
    discovered = {
        ".".join(p.parent.relative_to(_PY_ROOT).parts)
        for p in _PKG_ROOT.rglob("__init__.py")
        if "__pycache__" not in p.parts
    }
    assert "fish_scales_ops.moe_shared" in declared, "fish_scales_ops.moe_shared missing from pyproject.toml"
    missing = sorted(discovered - declared)
    extra = sorted(declared - discovered)
    assert not missing, f"Packages on disk missing from pyproject.toml: {missing}"
    assert not extra, f"Stale packages listed in pyproject.toml: {extra}"


def test_wheel_platform_tag_and_out_of_tree_venv_install(tmp_path: pathlib.Path) -> None:
    # Build in an isolated copy of python/ with a representative Linux .so under _lib/.
    pkg_src = tmp_path / "pkg_src"
    shutil.copytree(
        _PY_ROOT,
        pkg_src,
        ignore=shutil.ignore_patterns("_lib", "__pycache__", "*.pyc", "*.pyo", "*.egg-info", "build", "dist"),
    )
    lib_dir = pkg_src / "fish_scales_ops" / "_lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    (lib_dir / "libfso_kernels_sm100.so").write_bytes(b"\x7fELF-dummy-x86_64-so")
    (lib_dir / "libcute_dsl_runtime.so").write_bytes(b"\x7fELF-dummy-runtime-so")

    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    build_res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, setuptools.build_meta as bm; print(bm.build_wheel(sys.argv[1]))",
            str(dist_dir),
        ],
        cwd=str(pkg_src),
        capture_output=True,
        text=True,
    )
    assert build_res.returncode == 0, f"build_wheel failed:\n{build_res.stdout}\n{build_res.stderr}"

    whls = list(dist_dir.glob("*.whl"))
    assert len(whls) == 1, f"Expected 1 wheel, got {whls}"
    whl = whls[0]
    expected_plat = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    assert not whl.name.endswith("-any.whl"), f"Wheel must NOT be platform-agnostic py3-none-any: {whl.name}"
    assert expected_plat in whl.name, f"Expected platform tag {expected_plat!r} in {whl.name}"

    with zipfile.ZipFile(whl) as zf:
        names = set(zf.namelist())
        assert "fish_scales_ops/moe_shared/__init__.py" in names
        assert "fish_scales_ops/gdn/__init__.py" in names
        assert "fish_scales_ops/comm/__init__.py" in names
        assert "fish_scales_ops/_lib/libfso_kernels_sm100.so" in names
        wheel_meta_name = next(n for n in names if n.endswith(".dist-info/WHEEL"))
        wheel_meta = zf.read(wheel_meta_name).decode("utf-8")
        assert "Root-Is-Purelib: false" in wheel_meta, f"Unexpected WHEEL metadata:\n{wheel_meta}"
        assert f"Tag: py3-none-{expected_plat}" in wheel_meta, f"Unexpected Tag in WHEEL:\n{wheel_meta}"

    # Install built wheel into a fresh temp venv OUTSIDE the source tree and run CPU contract smoke tests.
    venv_dir = tmp_path / "fresh_venv"
    venv.create(str(venv_dir), with_pip=False, symlinks=True)
    venv_py = venv_dir / "bin" / "python"
    venv_site = pathlib.Path(
        subprocess.check_output(
            [str(venv_py), "-c", "import sysconfig; print(sysconfig.get_path('platlib'))"],
            text=True,
        ).strip()
    )
    base_site = pathlib.Path(sysconfig.get_path("purelib"))
    assert not (base_site / "fish_scales_ops").exists(), (
        f"Test runner venv unexpectedly has fish_scales_ops in {base_site}"
    )
    (venv_site / "_base_deps.pth").write_text(str(base_site) + "\n", encoding="utf-8")

    inst_res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--target", str(venv_site), str(whl)],
        capture_output=True,
        text=True,
    )
    assert inst_res.returncode == 0, f"pip install failed:\n{inst_res.stdout}\n{inst_res.stderr}"

    outside_cwd = tmp_path / "outside"
    outside_cwd.mkdir()
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["FSO_PORTABLE"] = "1"

    smoke_code = """
import pathlib, sys, torch
import fish_scales_ops as fso
import fish_scales_ops.moe_shared as moe_shared
import fish_scales_ops.gdn as gdn
import fish_scales_ops.comm as comm

venv_site = pathlib.Path(sys.argv[1]).resolve()
fso_file = pathlib.Path(fso.__file__).resolve()
assert fso_file.is_relative_to(venv_site), f"Imported outside venv: {fso_file}"
assert "cutlass" not in sys.modules
assert "tvm_ffi" not in sys.modules
assert fso.moe_shared is moe_shared
assert fso.gdn is gdn
assert fso.comm is comm
assert hasattr(torch.ops.fish_scales_ops_moe, "moe_layer_shared")
assert hasattr(torch.ops.fish_scales_ops_gdn, "gdn_decode")
assert hasattr(torch.ops.fish_scales_ops_comm, "p2p_allreduce")
bi = fso.build_info()
assert bi["version"] == fso.__version__
assert "sm100" in bi["arch_list"]
"""
    s_res = subprocess.run(
        [str(venv_py), "-W", "error::DeprecationWarning", "-c", smoke_code, str(venv_site)],
        cwd=str(outside_cwd),
        env=env,
        capture_output=True,
        text=True,
    )
    assert s_res.returncode == 0, f"Out-of-tree venv smoke failed:\n{s_res.stdout}\n{s_res.stderr}"

    # Run frozen 0.3.0 public surface test against the installed wheel from outside the repo.
    surf_res = subprocess.run(
        [str(venv_py), str(_REPO_ROOT / "contracts" / "0.3.0" / "tests" / "test_public_surface.py")],
        cwd=str(outside_cwd),
        env=env,
        capture_output=True,
        text=True,
    )
    assert surf_res.returncode == 0, f"test_public_surface failed on installed wheel:\n{surf_res.stdout}\n{surf_res.stderr}"


def test_arch_sm_version_and_loader_sm103a_preference_with_sm100f_fallback(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify _arch.sm_version() exposes (sm_major, sm_minor) from DeviceContext.
    b300_ctx = device_ctx.DeviceContext(0, 10, 3, 148, 232448, "NVIDIA B300")
    b200_ctx = device_ctx.DeviceContext(0, 10, 0, 132, 232448, "NVIDIA B200")
    monkeypatch.setattr(_arch, "get_device_ctx", lambda device=None: b300_ctx)
    assert _arch.sm_major() == 10
    assert _arch.sm_version() == (10, 3)

    lib_dir = tmp_path / "_lib"
    lib_dir.mkdir()
    so_100 = lib_dir / "libfso_kernels_sm100.so"
    meta_100 = lib_dir / "kernels_meta_sm100.json"
    so_103 = lib_dir / "libfso_kernels_sm103a.so"
    meta_103 = lib_dir / "kernels_meta_sm103a.json"
    so_100.write_bytes(b"sm100f-so")
    meta_100.write_text(json.dumps({"arch": "sm_100f", "so_file": so_100.name, "kernels": {}}), encoding="utf-8")

    monkeypatch.setattr(loader, "_LIB_DIR", lib_dir)
    monkeypatch.setattr(loader, "_METAS", {})
    monkeypatch.setattr(loader, "_MODULES", {})
    monkeypatch.setattr(loader, "_MODULE_SO_NAMES", {})

    # 2. On B300 (10, 3) when sm_103a is absent -> cleanly falls back to sm_100f!
    spec10 = loader._ARCH_FILES[10]
    assert loader._resolve_sm100_artifact(spec10, "so") == so_100
    assert loader._resolve_sm100_artifact(spec10, "meta") == meta_100
    assert loader.get_kernels_meta(10)["arch"] == "sm_100f"
    assert loader.has_aot_library(10) is True

    # 3. On B300 (10, 3) when sm_103a IS present -> prefers sm_103a!
    so_103.write_bytes(b"sm103a-so")
    meta_103.write_text(json.dumps({"arch": "sm_103a", "so_file": so_103.name, "kernels": {}}), encoding="utf-8")
    monkeypatch.setattr(loader, "_METAS", {})
    assert loader._resolve_sm100_artifact(spec10, "so") == so_103
    assert loader._resolve_sm100_artifact(spec10, "meta") == meta_103
    assert loader.get_kernels_meta(10)["arch"] == "sm_103a"

    # 4. On B200 (10, 0) even when sm_103a IS present -> stays on sm_100f!
    monkeypatch.setattr(_arch, "get_device_ctx", lambda device=None: b200_ctx)
    monkeypatch.setattr(loader, "_METAS", {})
    assert _arch.sm_version() == (10, 0)
    assert loader._resolve_sm100_artifact(spec10, "so") == so_100
    assert loader._resolve_sm100_artifact(spec10, "meta") == meta_100
    assert loader.get_kernels_meta(10)["arch"] == "sm_100f"
