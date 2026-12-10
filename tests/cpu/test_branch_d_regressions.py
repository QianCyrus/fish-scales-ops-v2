"""Branch D CPU-only regression tests (-O safe): loader shadowing, config/LRU caching,
scale contiguity guards, Gates 4/6/7 negative checks, aot_build isolation, BSD-3-Clause
compliance, bench rotation caps, and subprocess timeout cleanup.
"""
from __future__ import annotations

import ast
import copy
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from types import SimpleNamespace

import pytest
import torch

import build.aot_build as aot_build
import build.gates as gates_mod
import spec
from fish_scales_ops._core import config as cfg_mod, loader
from fish_scales_ops._ops.dense import base as dense_base
from fish_scales_ops._ops.quant import base as quant_base
from fish_scales_ops.dense import _contract_layout
from fish_scales_ops.gemm import fp8 as gemm_fp8
from spec.quant_contract import contract_layout
from spec.tuning_schema import validate_tuning
from tests.utils import bench as bench_utils
from tests.utils import subproc_030

pytestmark = pytest.mark.cpu

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _check(cond: bool, msg: str = "check failed") -> None:
    """Assertion helper that executes unconditionally even under `python -O`."""
    if not cond:
        raise AssertionError(msg)


def test_loader_prefers_repo_tuned_over_packaged_lib(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_tuned = tmp_path / "tuned"
    lib_dir = tmp_path / "_lib"
    repo_tuned.mkdir()
    lib_dir.mkdir()

    repo_data = {"source": "repo_tree", "families": {"quant": {"stride_waves": 4}}}
    pkg_data = {"source": "stale_lib_copy", "families": {"quant": {"stride_waves": 99}}}
    (repo_tuned / "sm90a.json").write_text(json.dumps(repo_data), encoding="utf-8")
    (lib_dir / "tuned_sm90a.json").write_text(json.dumps(pkg_data), encoding="utf-8")

    monkeypatch.setattr(loader, "_REPO_TUNED_DIR", repo_tuned)
    monkeypatch.setattr(loader, "_LIB_DIR", lib_dir)
    monkeypatch.setattr(loader, "_TUNINGS", {})

    got_repo = loader.get_tuning_table(9)
    _check(got_repo == repo_data, f"Expected repo tuned JSON to win over _lib, got {got_repo}")

    # When running from an installed wheel (no repo/tuned/<arch>.json), fall back to _lib/tuned_<arch>.json.
    (repo_tuned / "sm90a.json").unlink()
    monkeypatch.setattr(loader, "_TUNINGS", {})
    got_pkg = loader.get_tuning_table(9)
    _check(got_pkg == pkg_data, f"Expected packaged _lib fallback when repo tuned missing, got {got_pkg}")


def test_runtime_config_dead_fields_pruned_and_dynamic_env_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dead_fields = (
        "moe_fused_combine",
        "disable_smm",
        "disable_dsl",
        "disable_decode_dsl",
        "force_tile_k",
        "disable_overrides",
        "routing_compact_threads",
        "gather_quant_topk_static",
    )
    cfg_field_names = {f.name for f in cfg_mod.RuntimeConfig.__dataclass_fields__.values()}
    for df in dead_fields:
        _check(df not in cfg_field_names, f"Dead RuntimeConfig field {df!r} was not pruned")

    monkeypatch.setattr(cfg_mod, "_CFG", None)
    monkeypatch.delenv("FSO_DISABLE_PDL", raising=False)
    cfg = cfg_mod.get_config()
    _check(cfg.pdl_enabled is True and cfg_mod.pdl_enabled() is True, "PDL should default to enabled")

    monkeypatch.setenv("FSO_DISABLE_PDL", "1")
    _check(cfg.pdl_enabled is False and cfg_mod.pdl_enabled() is False, "FSO_DISABLE_PDL=1 must toggle dynamically")

    monkeypatch.setenv("FSO_DISABLE_PDL", "0")
    _check(cfg.pdl_enabled is True and cfg_mod.pdl_enabled() is True, "FSO_DISABLE_PDL=0 must re-enable dynamically")

    monkeypatch.delenv("FSO_FC2_SWAP", raising=False)
    _check(gemm_fp8._sm90_fc2_swap(False) is False, "unset FSO_FC2_SWAP should be False")
    monkeypatch.setenv("FSO_FC2_SWAP", "1")
    _check(gemm_fp8._sm90_fc2_swap(False) is True, "FSO_FC2_SWAP=1 should enable swap")
    monkeypatch.setenv("FSO_FC2_SWAP", "0")
    _check(gemm_fp8._sm90_fc2_swap(False) is False, "FSO_FC2_SWAP=0 should disable swap")


def test_smallm_rules_lru_cache_and_immutability(monkeypatch: pytest.MonkeyPatch) -> None:
    dense_base._plan_smallm_launch.cache_clear()
    dense_base._smallm_config.cache_clear()
    dense_base._sm120_smallm_rules_cached.cache_clear()

    monkeypatch.delenv("FSO_SMALLM_ROUTE", raising=False)
    monkeypatch.setattr(cfg_mod, "_CFG", None)

    r_first = dense_base.sm120_smallm_rules_impl(8, 4096, 2048, 170)
    r_first[0] = 999  # Mutate caller's list; cached tuple must remain untouched!
    r_second = dense_base.sm120_smallm_rules_impl(8, 4096, 2048, 170)
    _check(r_second[0] in (0, 1), f"Caller list mutation corrupted cache: {r_second}")
    info = dense_base._sm120_smallm_rules_cached.cache_info()
    _check(info.hits >= 1, f"Expected LRU cache hit on repeated sm120_smallm_rules_impl call, got {info}")


def test_raw_flat_i32_and_contiguous_scale_guards() -> None:
    row_major = torch.arange(32, dtype=torch.int32).reshape(8, 4)
    _check(torch.equal(dense_base.raw_flat_i32(row_major), torch.arange(32, dtype=torch.int32)))

    col_major = torch.arange(32, dtype=torch.int32).reshape(4, 8).t()
    _check(not col_major.is_contiguous() and col_major.t().is_contiguous())
    _check(torch.equal(dense_base.raw_flat_i32(col_major), torch.arange(32, dtype=torch.int32)))

    # Row-sliced column-major view: stride is (1, 8) with shape (4, 4); .contiguous() would silently transpose!
    sliced_col = col_major[:4, :]
    with pytest.raises(ValueError, match="scale tensor"):
        dense_base.raw_flat_i32(sliced_col)

    # Column-sliced row-major view: stride is (4, 1) with shape (8, 2); non-contiguous!
    sliced_row = row_major[:, :2]
    with pytest.raises(ValueError, match="scale tensor"):
        dense_base.raw_flat_i32(sliced_row)

    # repack scale 2D contiguity guard
    s_f32 = torch.ones((8, 4), dtype=torch.float32)
    quant_base.require_contiguous_scale_2d(s_f32, "repack_test", "s_f32")
    with pytest.raises(ValueError, match="not contiguous"):
        quant_base.require_contiguous_scale_2d(s_f32.t(), "repack_test", "s_f32")
    with pytest.raises(ValueError, match="not contiguous"):
        quant_base.require_contiguous_scale_2d(s_f32[:, :2], "repack_test", "s_f32")


def test_gate4_rejects_empty_missing_oob_and_unsynced_lib_tuned(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_tuning = json.loads((_REPO_ROOT / "tuned" / "sm90a.json").read_text(encoding="utf-8"))
    _check(validate_tuning(base_tuning, expected_archs=("sm_90a",)) == [], "valid sm90a tuning failed")
    _check(bool(validate_tuning(base_tuning, expected_archs=("sm_120a",))), "arch mismatch must fail")

    bad_cases = [
        ("dense_mxfp8", "splitk_max_s", 0),
        ("dense_mxfp8", "splitk_tile_ratio_den", 0),
        ("dense_mxfp8", "batch_invariant", 2),
        ("quant", "stride_waves", 0),
        ("quant", "pdl_enabled", -1),
        ("moe_grouped", "force_route", -2),
        ("attention", "decode_split_target_waves", 0),
    ]
    for fam, key, bad_val in bad_cases:
        mut = copy.deepcopy(base_tuning)
        mut["families"][fam][key] = bad_val
        errs = validate_tuning(mut, expected_archs=("sm_90a",))
        _check(bool(errs), f"Expected numeric bound failure for {fam}.{key}={bad_val}")

    # Empty TUNED_FILES must fail Gate 4.
    monkeypatch.setattr(gates_mod, "TUNED_FILES", ())
    ok_empty, msg_empty = gates_mod.gate_tuning_schema()
    _check(not ok_empty and "empty" in msg_empty.lower(), f"Empty TUNED_FILES must fail: {msg_empty}")

    # Missing tuned file must fail Gate 4.
    missing_p = tmp_path / "nonexistent_sm90a.json"
    monkeypatch.setattr(gates_mod, "TUNED_FILES", ((missing_p, tmp_path / "meta.json"),))
    monkeypatch.setattr(
        gates_mod,
        "TUNED_SPECS",
        ((missing_p, tmp_path / "pkg.json", tmp_path / "meta.json", ("sm_90a",)),),
    )
    ok_miss, msg_miss = gates_mod.gate_tuning_schema()
    _check(not ok_miss and "missing required tuning table" in msg_miss, f"Missing tuned must fail: {msg_miss}")

    # Out-of-sync _lib/tuned_<arch>.json must fail Gate 4.
    src_p = tmp_path / "sm90a.json"
    pkg_p = tmp_path / "tuned_sm90a.json"
    src_p.write_text(json.dumps(base_tuning), encoding="utf-8")
    stale_pkg = copy.deepcopy(base_tuning)
    stale_pkg["families"]["quant"]["stride_waves"] = 8
    pkg_p.write_text(json.dumps(stale_pkg), encoding="utf-8")
    monkeypatch.setattr(gates_mod, "TUNED_FILES", ((src_p, tmp_path / "meta.json"),))
    monkeypatch.setattr(
        gates_mod,
        "TUNED_SPECS",
        ((src_p, pkg_p, tmp_path / "meta.json", ("sm_90a",)),),
    )
    ok_desync, msg_desync = gates_mod.gate_tuning_schema()
    _check(not ok_desync and "differs from source" in msg_desync, f"Desynced _lib tuned must fail: {msg_desync}")


def test_gate6_multi_function_cuobjdump_and_missing_obj_rejection(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify _parse_cuobjdump_res inspects ALL functions via finditer (catching spills in helper/2nd kernel).
    multi_fn_out = (
        "\nResource usage:\n Common:\n  GLOBAL:0\n"
        " Function kernel_entry_0:\n"
        "  REG:32 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:128\n"
        " Function helper_spilling_fn_1:\n"
        "  REG:210 STACK:16 SHARED:2048 LOCAL:8 CONSTANT[0]:128\n"
    )
    monkeypatch.setattr(
        gates_mod.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=multi_fn_out, stderr=""),
    )
    funcs, reg, stack, local, smem, err = gates_mod._parse_cuobjdump_res("cuobjdump", tmp_path / "dummy.cubin")
    _check(err is None, f"Unexpected parse error: {err}")
    _check("kernel_entry_0" in funcs and "helper_spilling_fn_1" in funcs, f"Missing function names: {funcs}")
    _check((reg, stack, local, smem) == (210, 16, 8, 2048), f"Did not aggregate max across all functions: {(reg, stack, local, smem)}")

    # 2. Verify gate_binary_cubins fails when .o is missing or manifest kernel set is incomplete.
    fake_lib = tmp_path / "_lib"
    fake_lib.mkdir()
    (fake_lib / "libfso_kernels_sm120a.so").write_bytes(b"fake")
    fake_meta = fake_lib / "kernels_meta.json"
    fake_meta.write_text(
        json.dumps(
            {
                "arch": "sm_120a",
                "so_file": "libfso_kernels_sm120a.so",
                "kernels": {
                    "quantize_128x128_sm120": {
                        "cubin": "nonexistent/q.cubin",
                        "obj": "nonexistent/q.o",
                        "reg_cap": 64,
                        "family": "quant",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(gates_mod, "LIB_DIR", fake_lib)
    monkeypatch.setattr(gates_mod, "TUNED_FILES", ((tmp_path / "sm120a.json", fake_meta),))
    monkeypatch.setattr(gates_mod.shutil, "which", lambda name: "/usr/bin/cuobjdump")
    ok_g6, detail_g6 = gates_mod.gate_binary_cubins()
    _check(not ok_g6, "Gate 6 must fail on partial manifest & missing .o")
    _check("kernel set mismatch" in detail_g6 and "missing AOT .o object" in detail_g6, detail_g6)


def test_gate7_overridden_base_method_and_exact_token_matching(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "fish_scales_ops"
    qdir = pkg / "_ops" / "quant"
    qdir.mkdir(parents=True)
    (qdir / "base.py").write_text(
        "class QuantBase:\n"
        "    def overridden_dead(self):\n"
        "        return get_kernel(f'dead_overridden_{self._ARCH_SUFFIX}')\n"
        "    def overridden_with_super(self):\n"
        "        return get_kernel(f'alive_via_super_{self._ARCH_SUFFIX}')\n"
        "    def inherited_alive(self):\n"
        "        return get_kernel('exact_name_sm100')\n",
        encoding="utf-8",
    )
    (qdir / "sm100.py").write_text(
        "class QuantSM100(QuantBase):\n"
        "    def overridden_dead(self):\n"
        "        return 'pure_pytorch_no_super'\n"
        "    def overridden_with_super(self):\n"
        "        return super().overridden_with_super()\n",
        encoding="utf-8",
    )

    lits, pats = gates_mod._collect_arch_reachability(pkg, "sm_100f")
    _check(
        not gates_mod._kernel_reachable_for_arch("dead_overridden_sm100", lits, pats),
        "Kernel in base method overridden without super() must be flagged unreachable",
    )
    _check(
        gates_mod._kernel_reachable_for_arch("alive_via_super_sm100", lits, pats),
        "Kernel in base method called via super() must remain reachable",
    )
    _check(
        gates_mod._kernel_reachable_for_arch("exact_name_sm100", lits, pats),
        "Exact literal kernel name must be reachable",
    )
    _check(
        not gates_mod._kernel_reachable_for_arch("exact_name", lits, pats),
        "Prefix substring 'exact_name' must NOT match 'exact_name_sm100'",
    )
    _check(
        not gates_mod._kernel_reachable_for_arch("alive_via_super_sm120", lits, pats),
        "sm_120 symbol must NOT match sm_100f reachability scan",
    )


def test_aot_build_isolation_and_atomic_helpers(tmp_path: pathlib.Path) -> None:
    # sm_100f vs sm_103a output separation
    c100 = aot_build._ARCH_CONFIGS["sm_100f"]
    c103 = aot_build._ARCH_CONFIGS["sm_103a"]
    _check(c100["so_name"] != c103["so_name"], "sm_100f and sm_103a so_name must not clobber each other")
    _check(c100["meta_name"] != c103["meta_name"], "sm_100f and sm_103a meta_name must not clobber each other")

    # Atomic write helper leaves zero temp files and writes exact content
    dst = tmp_path / "atomic_test.json"
    aot_build._atomic_write_text(dst, '{"ok": true}\n')
    _check(dst.read_text(encoding="utf-8") == '{"ok": true}\n')
    _check(list(tmp_path.glob(".*.tmp")) == [], "Temporary files leaked after _atomic_write_text")

    # Partial --family build when other families are unbuilt must NOT target full libfso_kernels_<arch>.so
    s_quant = SimpleNamespace(name="k_quant", family="quant")
    s_dense = SimpleNamespace(name="k_dense", family="dense")
    comp = [{"name": "k_quant", "cached": True, "elapsed_s": 0.0, "obj": str(tmp_path / "k_quant.o"), "cubin": str(tmp_path / "k_quant.cubin"), "hash": "h1"}]
    link_specs, _, so_p, meta_p = aot_build._resolve_link_targets(
        "sm_120a", aot_build._ARCH_CONFIGS["sm_120a"], [s_quant, s_dense], [s_quant], comp, tmp_path, "quant"
    )
    _check([s.name for s in link_specs] == ["k_quant"], f"Unexpected link_specs: {link_specs}")
    _check(so_p.name == "libfso_kernels_sm120a_quant.so", f"Partial family build clobbered full .so: {so_p.name}")
    _check(meta_p.name == "kernels_meta_quant.json", f"Partial family build clobbered full meta: {meta_p.name}")


def test_compliance_license_pyproject_spec_docs_and_bench(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Root LICENSE, tracked python/LICENSE, and tracked python/fish_scales_ops/THIRD_PARTY_LICENSES
    lic_path = _REPO_ROOT / "LICENSE"
    py_lic_path = _REPO_ROOT / "python" / "LICENSE"
    tp_lic_path = _REPO_ROOT / "python" / "fish_scales_ops" / "THIRD_PARTY_LICENSES"
    _check(lic_path.is_file(), "Root LICENSE file missing")
    _check(py_lic_path.is_file(), "Tracked python/LICENSE file missing")
    _check(tp_lic_path.is_file(), "Tracked python/fish_scales_ops/THIRD_PARTY_LICENSES file missing")
    lic_txt = lic_path.read_text(encoding="utf-8")
    py_lic_txt = py_lic_path.read_text(encoding="utf-8")
    tp_lic_txt = tp_lic_path.read_text(encoding="utf-8")
    _check("Apache License" in lic_txt and "Version 2.0" in lic_txt, "Apache-2.0 missing from root LICENSE")
    _check(
        "Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES" in lic_txt and "BSD-3-Clause" in lic_txt,
        "NVIDIA BSD-3-Clause notice missing from root LICENSE",
    )
    _check(py_lic_txt == lic_txt, "python/LICENSE must match root LICENSE verbatim")
    for req_tok in (
        "BSD-3-Clause",
        "Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES",
        "CUTLASS",
        "FlashInfer",
        "Apache License",
        "Version 2.0",
    ):
        _check(req_tok in tp_lic_txt, f"python/fish_scales_ops/THIRD_PARTY_LICENSES missing {req_tok!r}")

    ls_res = subprocess.run(
        [
            "git",
            "-C",
            str(_REPO_ROOT),
            "ls-files",
            "--error-unmatch",
            "python/LICENSE",
            "python/fish_scales_ops/THIRD_PARTY_LICENSES",
        ],
        capture_output=True,
        text=True,
    )
    _check(
        ls_res.returncode == 0,
        f"python/LICENSE and python/fish_scales_ops/THIRD_PARTY_LICENSES must be git-tracked: {ls_res.stderr}",
    )

    # 2. pyproject.toml PEP 639 license + license-files + package-data & hermetic setuptools wheel/sdist build
    pyproject = tomllib.loads((_REPO_ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8"))
    bs_reqs = pyproject["build-system"]["requires"]
    _check(not any("torch" in r for r in bs_reqs), f"torch must not be in build-system.requires: {bs_reqs}")
    lic_raw = pyproject["project"]["license"]
    lic_decl = lic_raw if isinstance(lic_raw, str) else lic_raw["text"]
    _check("Apache-2.0" in lic_decl and "BSD-3-Clause" in lic_decl, f"Unexpected project.license: {lic_decl}")
    _check(
        pyproject["project"].get("license-files") == ["LICENSE", "fish_scales_ops/THIRD_PARTY_LICENSES"],
        f"Unexpected project.license-files: {pyproject['project'].get('license-files')}",
    )
    pkg_data_fso = pyproject["tool"]["setuptools"]["package-data"]["fish_scales_ops"]
    _check(
        "THIRD_PARTY_LICENSES" in pkg_data_fso,
        f"THIRD_PARTY_LICENSES missing from [tool.setuptools.package-data].fish_scales_ops: {pkg_data_fso}",
    )

    # Build both wheel and sdist via setuptools.build_meta in an isolated temp copy WITHOUT _lib/* AOT files
    pkg_src = tmp_path / "python_pkg_src"
    shutil.copytree(
        _REPO_ROOT / "python",
        pkg_src,
        ignore=shutil.ignore_patterns("_lib", "__pycache__", "*.pyc", "*.pyo", "*.egg-info", "build", "dist"),
    )
    (pkg_src / "fish_scales_ops" / "_lib").mkdir(parents=True, exist_ok=True)
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    build_code = (
        "import sys, setuptools.build_meta as bm\n"
        "d = sys.argv[1]\n"
        "print('WHEEL=' + bm.build_wheel(d))\n"
        "print('SDIST=' + bm.build_sdist(d))\n"
    )
    b_res = subprocess.run(
        [sys.executable, "-c", build_code, str(dist_dir)],
        cwd=str(pkg_src),
        capture_output=True,
        text=True,
    )
    _check(
        b_res.returncode == 0,
        f"setuptools.build_meta failed on python/pyproject.toml:\nSTDOUT:\n{b_res.stdout}\nSTDERR:\n{b_res.stderr}",
    )
    whls = list(dist_dir.glob("*.whl"))
    sdists = list(dist_dir.glob("*.tar.gz"))
    _check(len(whls) == 1 and len(sdists) == 1, f"Expected 1 wheel and 1 sdist, got {whls}, {sdists}")
    with zipfile.ZipFile(whls[0]) as zf:
        wnames = set(zf.namelist())
        _check("fish_scales_ops/THIRD_PARTY_LICENSES" in wnames, f"Wheel missing package THIRD_PARTY_LICENSES: {wnames}")
        _check(
            any(n.endswith(".dist-info/licenses/LICENSE") for n in wnames),
            f"Wheel .dist-info missing LICENSE: {wnames}",
        )
        _check(
            any(n.endswith(".dist-info/licenses/fish_scales_ops/THIRD_PARTY_LICENSES") for n in wnames),
            f"Wheel .dist-info missing fish_scales_ops/THIRD_PARTY_LICENSES: {wnames}",
        )
        meta_entry = next(n for n in wnames if n.endswith(".dist-info/METADATA"))
        meta_txt = zf.read(meta_entry).decode("utf-8")
        _check(
            "Apache-2.0 AND BSD-3-Clause" in meta_txt,
            f"Wheel METADATA missing Apache-2.0 AND BSD-3-Clause:\n{meta_txt}",
        )
    with tarfile.open(sdists[0], "r:gz") as tf:
        snames = set(tf.getnames())
        _check(any(n.endswith("/LICENSE") for n in snames), f"Sdist missing LICENSE: {snames}")
        _check(
            any(n.endswith("/fish_scales_ops/THIRD_PARTY_LICENSES") for n in snames),
            f"Sdist missing fish_scales_ops/THIRD_PARTY_LICENSES: {snames}",
        )

    # 3. Dead spec/op_schemas.py removed & dense._contract_layout matches spec.quant_contract.contract_layout
    _check(not (_REPO_ROOT / "spec" / "op_schemas.py").exists(), "Dead spec/op_schemas.py still exists")
    _check("op_schemas" not in spec.__all__, f"op_schemas still in spec.__all__: {spec.__all__}")
    for m in (9, 10, 12):
        _check(_contract_layout(m) == contract_layout(m), f"_contract_layout({m}) drifted from spec")

    # 4. README.md & README_zh.md BSD-3-Clause attribution, no Dense `silu` claim, valid Python example syntax
    for rname in ("README.md", "README_zh.md"):
        rtxt = (_REPO_ROOT / rname).read_text(encoding="utf-8")
        _check("BSD-3-Clause" in rtxt, f"{rname} missing BSD-3-Clause attribution")
        _check("fso.moe.router_topk" not in rtxt, f"{rname} still contains broken fso.moe.router_topk")
        _check("155.3" not in rtxt, f"{rname} contains stale 155.3 µs benchmark figure")
        for line in rtxt.splitlines():
            if "**2. Dense" in line:
                _check("`silu`" not in line, f"{rname} Dense catalog row still claims nonexistent silu: {line}")
        # Parse the ```python usage block with ast.parse
        py_block = rtxt.split("```python\n", 1)[1].split("```", 1)[0]
        ast.parse(py_block, filename=rname)

    # 5. bench/README.md, bench/README_zh.md, and bench/BENCHMARK_SUMMARY.md agree on 5090 EP=2 M=32/64 numbers
    b_readme = (_REPO_ROOT / "bench" / "README.md").read_text(encoding="utf-8")
    b_readme_zh = (_REPO_ROOT / "bench" / "README_zh.md").read_text(encoding="utf-8")
    b_summary = (_REPO_ROOT / "bench" / "BENCHMARK_SUMMARY.md").read_text(encoding="utf-8")
    for doc_name, doc_txt in (
        ("bench/README.md", b_readme),
        ("bench/README_zh.md", b_readme_zh),
        ("bench/BENCHMARK_SUMMARY.md", b_summary),
    ):
        for token in ("160.60", "223.50", "144.91", "204.45"):
            _check(token in doc_txt, f"5090 EP=2 token {token} missing from {doc_name}")
        _check("155.3" not in doc_txt, f"Stale 155.3 µs still present in {doc_name}")
    for stale_zh in ("160.9 µs", "169.3 µs"):
        _check(stale_zh not in b_readme_zh, f"Stale {stale_zh!r} still present in bench/README_zh.md")

    # 6. bench_qwen3_4b_mlp_forward._build_mlp_fn("bf16", 10) works without importing fish_scales_ops
    import importlib.util

    mlp_path = _REPO_ROOT / "bench" / "gemm" / "python" / "bench_qwen3_4b_mlp_forward.py"
    mod_spec = importlib.util.spec_from_file_location("_test_bench_mlp_fwd", mlp_path)
    _check(mod_spec is not None and mod_spec.loader is not None, "Failed loading bench_qwen3_4b_mlp_forward.py")
    mlp_mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mlp_mod)

    monkeypatch.setitem(sys.modules, "fish_scales_ops", None)
    monkeypatch.setattr(
        mlp_mod,
        "_make_bf16_weights",
        lambda: (torch.ones((16, 8), dtype=torch.bfloat16), torch.ones((8, 8), dtype=torch.bfloat16)),
    )
    fn_bf16 = mlp_mod._build_mlp_fn("bf16", 10)
    out = fn_bf16(torch.ones((2, 8), dtype=torch.bfloat16))
    _check(tuple(out.shape) == (2, 8), f"Unexpected bf16 ref MLP output shape: {out.shape}")


def test_bench_cold_rotations_max_r_cap_and_subproc_timeout_cleanup(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Tiny unit_bytes with large VRAM budget must still honor max_r (never explode to 829k rotations).
    rot = bench_utils.compute_cold_rotations(
        unit_bytes=128,
        l2_bytes=60 * 1024 * 1024,
        target_mult=3.0,
        min_mult=2.0,
        max_r=16,
        full_copy_bytes=128,
        vram_budget_bytes=40 * (1024**3),
    )
    _check(rot == 16, f"compute_cold_rotations ignored max_r=16 and returned {rot}")

    # Fso030Session startup timeout must terminate child, close pipes, and remove tempdir.
    fake_030 = tmp_path / "fake_030_python"
    (fake_030 / "fish_scales_ops").mkdir(parents=True)
    (fake_030 / "fish_scales_ops" / "__init__.py").write_text("", encoding="utf-8")

    monkeypatch.setattr(subproc_030, "_WORKER_BOOTSTRAP", "import time\ntime.sleep(30)\n")
    created_sessions: list[subproc_030.Fso030Session] = []
    orig_init = subproc_030.Fso030Session.__init__

    def _tracking_init(self, *args, **kwargs):
        created_sessions.append(self)
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(subproc_030.Fso030Session, "__init__", _tracking_init)
    with pytest.raises(TimeoutError):
        subproc_030.Fso030Session(str(fake_030), startup_timeout_s=0.15, exclusive_mode=False)

    _check(len(created_sessions) == 1, "Expected tracked Fso030Session instance")
    sess = created_sessions[0]
    _check(sess._closed is True, "Timed-out Fso030Session was not closed")
    _check(sess._proc is not None and sess._proc.poll() is not None, "Timed-out worker process still running")
    _check(not os.path.exists(sess._tmpdir), f"Timed-out session leaked tempdir {sess._tmpdir}")


def test_pytest_collects_2gpu_and_issue11_entrypoints() -> None:
    import tests.test_cross_device_2gpu as mod_2gpu
    import tests.test_issue11_concurrency as mod_i11

    _check(callable(getattr(mod_2gpu, "test_cross_device_2gpu_eager_and_cudagraph", None)))
    _check(callable(getattr(mod_i11, "test_issue11_concurrent_stream_cudagraph", None)))
