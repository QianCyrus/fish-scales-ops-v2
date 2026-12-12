"""CPU-only unit tests for P0-1 AOT incremental build & link integrity (`build/aot_build.py`).

Verifies:
  1. `--family` builds ALWAYS emit isolated `<so_stem>_<family>.so` + `<meta_stem>_<family>.json`
     even when sibling `.o`/`.cubin` files exist in `build_dir`, and NEVER clobber canonical outputs.
  2. Canonical links enforce full cache-tag & content SHA-256 validation for EVERY `.o`/`.cubin`
     and refuse missing, untagged, stale-tag, or byte-corrupted objects.
  3. Link cache keys incorporate content SHA-256 of ALL input `.o` and `.cubin` objects,
     linker flags, and bundled runtime library hashes.
  4. Per-kernel source hashes include compiler flags, CuTe-DSL version, ptxas/CUDA version,
     and ONLY per-kernel actual dependency files + spec/fake_args closure (editing Attention
     manifest does NOT bust Dense GEMM caches!).
  5. Atomic bundle publication seals `.so`, `kernels_meta*.json`, and `tuned_*.json` together,
     and `verify_bundle_seal` detects tampering of any file in the bundle.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import pathlib
import shutil
from types import SimpleNamespace

import pytest

import build.aot_build as aot_build

pytestmark = pytest.mark.cpu

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _make_fake_kernel_artifacts(
    build_dir: pathlib.Path,
    arch: str,
    spec,
    dsl_ver: str,
    *,
    obj_bytes: bytes = b"ELF-OBJ-DATA",
    cubin_bytes: bytes = b"ELF-CUBIN-DATA",
    write_tag: bool = True,
    tag_override: str | None = None,
    ptxas_ver: str = "release 13.0, V13.0.88",
    compile_opts: str | None = None,
    root: pathlib.Path | None = None,
) -> dict:
    build_dir.mkdir(parents=True, exist_ok=True)
    obj_p = build_dir / f"{spec.name}.o"
    cubin_p = build_dir / f"{spec.name}.cubin"
    hash_p = build_dir / f"{spec.name}.sha256"
    obj_p.write_bytes(obj_bytes)
    cubin_p.write_bytes(cubin_bytes)
    obj_sha = hashlib.sha256(obj_bytes).hexdigest()
    cubin_sha = hashlib.sha256(cubin_bytes).hexdigest()
    tag = (
        tag_override
        if tag_override is not None
        else aot_build._compute_cache_tag(
            arch, spec, dsl_ver, ptxas_ver=ptxas_ver, compile_opts=compile_opts, root=root
        )
    )
    if write_tag:
        aot_build._write_cache_sentinel(hash_p, tag, obj_sha, cubin_sha)
    else:
        hash_p.unlink(missing_ok=True)
    return {
        "name": spec.name,
        "cached": True,
        "elapsed_s": 0.0,
        "obj": str(obj_p),
        "cubin": str(cubin_p),
        "hash": tag,
        "obj_sha256": obj_sha,
        "cubin_sha256": cubin_sha,
    }


def test_family_build_stays_isolated_even_with_stale_or_untagged_sibling_objects(
    tmp_path: pathlib.Path,
) -> None:
    arch = "sm_120a"
    cfg = aot_build._ARCH_CONFIGS[arch]
    dsl_ver = "4.8.1"
    ptxas_ver = "release 13.0, V13.0.88"
    specs = aot_build._load_arch_kernels(arch)
    s_quant = next(s for s in specs if s.family == "quant")
    s_dense = next(s for s in specs if s.family == "dense")

    bdir = tmp_path / "build_artifacts" / arch
    lib_dir = tmp_path / "_lib"
    lib_dir.mkdir(parents=True)

    # Create a canonical .so + meta beforehand to verify --family never targets them.
    canon_so = lib_dir / cfg["so_name"]
    canon_meta = lib_dir / cfg["meta_name"]
    canon_so.write_bytes(b"CANONICAL-SO")
    canon_meta.write_text('{"canonical": true}\n', encoding="utf-8")

    # Place valid quant artifact AND an untagged stale sibling dense .o + .cubin in build_dir!
    rec_q = _make_fake_kernel_artifacts(bdir, arch, s_quant, dsl_ver, ptxas_ver=ptxas_ver)
    _make_fake_kernel_artifacts(
        bdir, arch, s_dense, dsl_ver, obj_bytes=b"STALE-UNTAGGED-DENSE", write_tag=False, ptxas_ver=ptxas_ver
    )

    link_specs, by_name, so_p, meta_p = aot_build._resolve_link_targets(
        arch,
        cfg,
        [s_quant, s_dense],
        [s_quant],
        [rec_q],
        bdir,
        family="quant",
        lib_dir=lib_dir,
        dsl_ver=dsl_ver,
        ptxas_ver=ptxas_ver,
        validate_cache=True,
    )
    assert [s.name for s in link_specs] == [s_quant.name]
    assert set(by_name.keys()) == {s_quant.name}
    assert so_p == lib_dir / "libfso_kernels_sm120a_quant.so"
    assert meta_p == lib_dir / "kernels_meta_quant.json"
    assert so_p != canon_so and meta_p != canon_meta
    assert canon_so.read_bytes() == b"CANONICAL-SO"

    # Even when the sibling dense object HAS a valid tag, --family quant STILL writes isolated output.
    _make_fake_kernel_artifacts(bdir, arch, s_dense, dsl_ver, write_tag=True, ptxas_ver=ptxas_ver)
    link_specs2, _, so_p2, meta_p2 = aot_build._resolve_link_targets(
        arch,
        cfg,
        [s_quant, s_dense],
        [s_quant],
        [rec_q],
        bdir,
        family="quant",
        lib_dir=lib_dir,
        dsl_ver=dsl_ver,
        ptxas_ver=ptxas_ver,
        validate_cache=True,
    )
    assert [s.name for s in link_specs2] == [s_quant.name]
    assert so_p2.name == "libfso_kernels_sm120a_quant.so"
    assert meta_p2.name == "kernels_meta_quant.json"


def test_canonical_link_refuses_untagged_stale_or_corrupted_objects(
    tmp_path: pathlib.Path,
) -> None:
    arch = "sm_100f"
    cfg = aot_build._ARCH_CONFIGS[arch]
    dsl_ver = "4.8.1"
    ptxas_ver = "release 13.0, V13.0.88"
    specs = aot_build._load_arch_kernels(arch)
    s_a = next(s for s in specs if s.family == "quant")
    s_b = next(s for s in specs if s.family == "dense")
    bdir = tmp_path / "build_artifacts" / arch
    lib_dir = tmp_path / "_lib"

    # 1. Valid pair succeeds.
    rec_a = _make_fake_kernel_artifacts(bdir, arch, s_a, dsl_ver, ptxas_ver=ptxas_ver)
    rec_b = _make_fake_kernel_artifacts(bdir, arch, s_b, dsl_ver, ptxas_ver=ptxas_ver)
    ls, _, so_p, meta_p = aot_build._resolve_link_targets(
        arch,
        cfg,
        [s_a, s_b],
        [s_a, s_b],
        [rec_a, rec_b],
        bdir,
        family=None,
        lib_dir=lib_dir,
        dsl_ver=dsl_ver,
        ptxas_ver=ptxas_ver,
        validate_cache=True,
    )
    assert [s.name for s in ls] == [s_a.name, s_b.name]
    assert so_p.name == cfg["so_name"] and meta_p.name == cfg["meta_name"]

    # 2. Missing .sha256 tag -> refused.
    (bdir / f"{s_b.name}.sha256").unlink()
    with pytest.raises(RuntimeError, match="untagged object"):
        aot_build._resolve_link_targets(
            arch,
            cfg,
            [s_a, s_b],
            [s_a, s_b],
            [rec_a, rec_b],
            bdir,
            family=None,
            lib_dir=lib_dir,
            dsl_ver=dsl_ver,
            ptxas_ver=ptxas_ver,
            validate_cache=True,
        )

    # 3. Stale cache tag -> refused.
    _make_fake_kernel_artifacts(
        bdir, arch, s_b, dsl_ver, tag_override="deadbeef:dsl=4.0.0:iso=3", ptxas_ver=ptxas_ver
    )
    with pytest.raises(RuntimeError, match="stale or corrupted"):
        aot_build._resolve_link_targets(
            arch,
            cfg,
            [s_a, s_b],
            [s_a, s_b],
            [rec_a, rec_b],
            bdir,
            family=None,
            lib_dir=lib_dir,
            dsl_ver=dsl_ver,
            ptxas_ver=ptxas_ver,
            validate_cache=True,
        )

    # 4. Valid tag but mutated .o bytes on disk -> refused.
    _make_fake_kernel_artifacts(bdir, arch, s_b, dsl_ver, obj_bytes=b"GOOD-OBJ", ptxas_ver=ptxas_ver)
    (bdir / f"{s_b.name}.o").write_bytes(b"MUTATED-OBJ")
    with pytest.raises(RuntimeError, match="stale or corrupted"):
        aot_build._resolve_link_targets(
            arch,
            cfg,
            [s_a, s_b],
            [s_a, s_b],
            [rec_a, rec_b],
            bdir,
            family=None,
            lib_dir=lib_dir,
            dsl_ver=dsl_ver,
            ptxas_ver=ptxas_ver,
            validate_cache=True,
        )


def test_source_hash_toolchain_sensitivity_and_per_manifest_independence(
    tmp_path: pathlib.Path,
) -> None:
    # Build a miniature isolated repo mirror with independent attention & dense manifests.
    fake_root = tmp_path / "repo"
    (fake_root / "build").mkdir(parents=True)
    (fake_root / "kernels" / "common").mkdir(parents=True)
    (fake_root / "kernels" / "sm120").mkdir(parents=True)

    (fake_root / "kernels" / "common" / "shared_math.py").write_text("SCALE = 1.0\n", encoding="utf-8")
    (fake_root / "kernels" / "sm120" / "dense_mod.py").write_text(
        "from kernels.common import shared_math\ndef k_dense(): return shared_math.SCALE\n",
        encoding="utf-8",
    )
    (fake_root / "kernels" / "sm120" / "attn_mod.py").write_text(
        "def k_attn(): return 42\n",
        encoding="utf-8",
    )
    (fake_root / "build" / "m_shared.py").write_text(
        "def helper_arg(): return 1\n",
        encoding="utf-8",
    )
    (fake_root / "build" / "m_dense.py").write_text(
        "from build.m_shared import helper_arg\ndef dense_args(c, k): return (helper_arg(), 128)\n",
        encoding="utf-8",
    )
    (fake_root / "build" / "m_attn.py").write_text(
        "def attn_args(c, k): return (64,)\n",
        encoding="utf-8",
    )

    def _fn_stub(mod_name: str, fn_name: str):
        def _f(c, k):
            return ()

        _f.__module__ = mod_name
        _f.__name__ = fn_name
        return _f

    spec_dense = SimpleNamespace(
        name="dense_k",
        module="kernels.sm120.dense_mod",
        fn="k_dense",
        family="dense",
        tuning_family="dense_mxfp8",
        route_fields=("pdl_enabled",),
        reg_cap=168,
        workspace_formula="0",
        make_fake_args=_fn_stub("build.m_dense", "dense_args"),
    )
    spec_attn = SimpleNamespace(
        name="attn_k",
        module="kernels.sm120.attn_mod",
        fn="k_attn",
        family="attention",
        tuning_family="attention",
        route_fields=("pdl_enabled",),
        reg_cap=128,
        workspace_formula="0",
        make_fake_args=_fn_stub("build.m_attn", "attn_args"),
    )

    base_dense = aot_build._compute_cache_tag(
        "sm_120a", spec_dense, "4.8.1", ptxas_ver="V13.0.88", compile_opts="--gpu-arch sm_120a", root=fake_root
    )
    base_attn = aot_build._compute_cache_tag(
        "sm_120a", spec_attn, "4.8.1", ptxas_ver="V13.0.88", compile_opts="--gpu-arch sm_120a", root=fake_root
    )

    # 1. Editing Attention manifest MUST NOT bust Dense GEMM cache, while busting Attention cache!
    (fake_root / "build" / "m_attn.py").write_text(
        "def attn_args(c, k): return (128,)  # updated attention manifest\n",
        encoding="utf-8",
    )
    after_attn_edit_dense = aot_build._compute_cache_tag(
        "sm_120a", spec_dense, "4.8.1", ptxas_ver="V13.0.88", compile_opts="--gpu-arch sm_120a", root=fake_root
    )
    after_attn_edit_attn = aot_build._compute_cache_tag(
        "sm_120a", spec_attn, "4.8.1", ptxas_ver="V13.0.88", compile_opts="--gpu-arch sm_120a", root=fake_root
    )
    assert after_attn_edit_dense == base_dense, "Editing attention manifest must NOT bust dense cache!"
    assert after_attn_edit_attn != base_attn, "Editing attention manifest MUST bust attention cache!"

    # 2. Editing dense's transitive kernel dependency busts dense ONLY, not attention!
    (fake_root / "kernels" / "common" / "shared_math.py").write_text("SCALE = 2.0\n", encoding="utf-8")
    after_dep_dense = aot_build._compute_cache_tag(
        "sm_120a", spec_dense, "4.8.1", ptxas_ver="V13.0.88", compile_opts="--gpu-arch sm_120a", root=fake_root
    )
    after_dep_attn = aot_build._compute_cache_tag(
        "sm_120a", spec_attn, "4.8.1", ptxas_ver="V13.0.88", compile_opts="--gpu-arch sm_120a", root=fake_root
    )
    assert after_dep_dense != base_dense, "Editing transitive kernel dependency must bust dense cache!"
    assert after_dep_attn == after_attn_edit_attn, "Unrelated kernel must not be busted by dense dependency!"

    # 3. Editing compiler flags, dsl version, or ptxas version MUST bust cache!
    tag_flags = aot_build._compute_cache_tag(
        "sm_120a", spec_dense, "4.8.1", ptxas_ver="V13.0.88", compile_opts="--gpu-arch sm_120a --opt 3", root=fake_root
    )
    tag_dsl = aot_build._compute_cache_tag(
        "sm_120a", spec_dense, "4.9.0", ptxas_ver="V13.0.88", compile_opts="--gpu-arch sm_120a", root=fake_root
    )
    tag_ptxas = aot_build._compute_cache_tag(
        "sm_120a", spec_dense, "4.8.1", ptxas_ver="V13.1.0", compile_opts="--gpu-arch sm_120a", root=fake_root
    )
    assert len({after_dep_dense, tag_flags, tag_dsl, tag_ptxas}) == 4

    # 4. Real repo check: sm_120a dense kernel dependency list excludes manifest_attn.py & attn_*.py.
    real_dense = next(s for s in aot_build._load_arch_kernels("sm_120a") if s.family == "dense")
    real_deps = {str(p.relative_to(_REPO_ROOT)) for p in aot_build._kernel_dependency_files(real_dense.module)}
    assert not any("attn" in d or "manifest" in d for d in real_deps), f"Unexpected deps for dense: {real_deps}"


def test_link_key_and_atomic_bundle_seal_tamper_detection(tmp_path: pathlib.Path) -> None:
    arch = "sm_100f"
    cfg = aot_build._ARCH_CONFIGS[arch]
    bdir = tmp_path / "b"
    lib_dir = tmp_path / "_lib"
    bdir.mkdir()
    lib_dir.mkdir()

    s1 = SimpleNamespace(name="k_one")
    obj1 = bdir / "k_one.o"
    cub1 = bdir / "k_one.cubin"
    obj1.write_bytes(b"OBJ-V1")
    cub1.write_bytes(b"CUBIN-V1")

    by_name = {
        "k_one": {
            "name": "k_one",
            "obj": str(obj1),
            "cubin": str(cub1),
            "hash": "tag1",
        }
    }
    flags_a = ["gcc", "-shared", "-Wl,-rpath,$ORIGIN"]
    flags_b = ["gcc", "-shared", "-Wl,-rpath,$ORIGIN", "-Wl,-O1"]
    rt_a = {"libcute_dsl_runtime.so": "aa" * 32}
    rt_b = {"libcute_dsl_runtime.so": "bb" * 32}

    k_base = aot_build._compute_link_key(arch, [s1], copy.deepcopy(by_name), flags_a, rt_a)
    k_flags = aot_build._compute_link_key(arch, [s1], copy.deepcopy(by_name), flags_b, rt_a)
    k_rt = aot_build._compute_link_key(arch, [s1], copy.deepcopy(by_name), flags_a, rt_b)
    assert len({k_base, k_flags, k_rt}) == 3

    obj1.write_bytes(b"OBJ-V2")
    k_obj = aot_build._compute_link_key(arch, [s1], copy.deepcopy(by_name), flags_a, rt_a)
    assert k_obj != k_base

    cub1.write_bytes(b"CUBIN-V2")
    k_cub = aot_build._compute_link_key(arch, [s1], copy.deepcopy(by_name), flags_a, rt_a)
    assert k_cub != k_obj

    # Build a valid sealed bundle and verify mismatch detection on every component.
    so_p = lib_dir / cfg["so_name"]
    tuned_p = lib_dir / cfg["tuned_dst"]
    meta_p = lib_dir / cfg["meta_name"]
    so_p.write_bytes(b"FAKE-ELF-SO-V1")
    tuned_p.write_text('{"schema_version": 1}\n', encoding="utf-8")
    so_sha = aot_build._file_sha256(so_p)
    tuned_sha = aot_build._file_sha256(tuned_p)
    seal = aot_build._compute_bundle_seal(arch, so_p.name, so_sha, tuned_p.name, tuned_sha, k_cub)
    meta_obj = {
        "schema_version": 1,
        "bundle_version": aot_build.BUNDLE_VERSION,
        "bundle_seal": seal,
        "arch": arch,
        "so_file": so_p.name,
        "so_sha256": so_sha,
        "tuned_file": tuned_p.name,
        "tuned_sha256": tuned_sha,
        "link_key": k_cub,
        "kernels": {},
    }
    meta_p.write_text(json.dumps(meta_obj), encoding="utf-8")

    ok, msg = aot_build.verify_bundle_seal(lib_dir, arch)
    assert ok, msg

    # Tamper .so -> detected.
    so_p.write_bytes(b"TAMPERED-SO")
    ok_so, msg_so = aot_build.verify_bundle_seal(lib_dir, arch)
    assert not ok_so and ".so SHA-256 mismatch" in msg_so
    so_p.write_bytes(b"FAKE-ELF-SO-V1")

    # Tamper tuned JSON -> detected.
    tuned_p.write_text('{"schema_version": 2}\n', encoding="utf-8")
    ok_t, msg_t = aot_build.verify_bundle_seal(lib_dir, arch)
    assert not ok_t and "tuned JSON SHA-256 mismatch" in msg_t
    tuned_p.write_text('{"schema_version": 1}\n', encoding="utf-8")

    # Tamper bundle_seal -> detected.
    bad_meta = copy.deepcopy(meta_obj)
    bad_meta["bundle_seal"] = "0" * 64
    meta_p.write_text(json.dumps(bad_meta), encoding="utf-8")
    ok_s, msg_s = aot_build.verify_bundle_seal(lib_dir, arch)
    assert not ok_s and "bundle_seal mismatch" in msg_s



def test_spec_manifest_fingerprint_walks_closures_partials_and_defaults(
    tmp_path: pathlib.Path,
) -> None:
    """Regression for BLOCKING-1: closure/partial-wrapped make_fake_args must hash wrapped helpers & constants."""
    import build.manifest_sm100 as manifest_sm100

    fake_root = tmp_path / "repo"
    shutil.copytree(_REPO_ROOT / "build", fake_root / "build", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    sm100_by_name = {s.name: s for s in aot_build._load_arch_kernels("sm_100f")}
    s_peak = sm100_by_name["sm100_peak_256x192_c2x1_id"]
    s_slot = sm100_by_name["sm100_moe_slot_plain"]
    s_slot_fp4 = sm100_by_name["sm100_moe_slot_plain_fp4"]

    fp_peak_base = aot_build._spec_manifest_fingerprint(s_peak, root=fake_root)
    fp_slot_base = aot_build._spec_manifest_fingerprint(s_slot, root=fake_root)
    fp_slot_fp4_base = aot_build._spec_manifest_fingerprint(s_slot_fp4, root=fake_root)
    # Deterministic across repeated calls.
    assert fp_peak_base == aot_build._spec_manifest_fingerprint(s_peak, root=fake_root)
    assert fp_slot_fp4_base == aot_build._spec_manifest_fingerprint(s_slot_fp4, root=fake_root)

    m100_path = fake_root / "build" / "manifest_sm100.py"
    m100_orig = m100_path.read_text(encoding="utf-8")

    # 1. Editing wrapped helper `_sm100_peak_args` busts `_with_pdl_arg(_sm100_peak_args)` without busting MoE slot.
    edited_peak = m100_orig.replace(
        "def _sm100_peak_args(cute, cutlass):\n    from cutlass.cute.runtime import make_fake_compact_tensor\n    sym_m = cute.sym_int()\n    sym_n = cute.sym_int(divisibility=16)",
        "def _sm100_peak_args(cute, cutlass):\n    from cutlass.cute.runtime import make_fake_compact_tensor\n    sym_m = cute.sym_int()\n    sym_n = cute.sym_int(divisibility=32)",
        1,
    )
    assert edited_peak != m100_orig
    m100_path.write_text(edited_peak, encoding="utf-8")
    assert aot_build._spec_manifest_fingerprint(s_peak, root=fake_root) != fp_peak_base
    assert aot_build._spec_manifest_fingerprint(s_slot, root=fake_root) == fp_slot_base
    m100_path.write_text(m100_orig, encoding="utf-8")

    # 2. Editing `_sm100_moe_slot_plain_args` busts BOTH `_with_pdl_arg(...)` and nested `_fp4_weight_args(_with_pdl_arg(...))`.
    edited_slot = m100_orig.replace(
        "_f1d(cute, cutlass.Uint16, 2),         # mOut0 (BF16 D, 2B aligned on slot route)",
        "_f1d(cute, cutlass.Uint16, 16),        # mOut0 (BF16 D, 16B aligned on slot route)",
        1,
    )
    assert edited_slot != m100_orig
    m100_path.write_text(edited_slot, encoding="utf-8")
    assert aot_build._spec_manifest_fingerprint(s_slot, root=fake_root) != fp_slot_base
    assert aot_build._spec_manifest_fingerprint(s_slot_fp4, root=fake_root) != fp_slot_fp4_base
    assert aot_build._spec_manifest_fingerprint(s_peak, root=fake_root) == fp_peak_base
    m100_path.write_text(m100_orig, encoding="utf-8")

    # 3. Changing captured closure constant `weight_indices=(1,)` -> `(1, 3)` inside `_fp4_weight_args` busts fingerprint.
    s_slot_fp4_alt = SimpleNamespace(
        name=s_slot_fp4.name,
        module=s_slot_fp4.module,
        fn=s_slot_fp4.fn,
        family=s_slot_fp4.family,
        tuning_family=s_slot_fp4.tuning_family,
        route_fields=s_slot_fp4.route_fields,
        reg_cap=s_slot_fp4.reg_cap,
        workspace_formula=s_slot_fp4.workspace_formula,
        make_fake_args=manifest_sm100._fp4_weight_args(s_slot.make_fake_args, (1, 3)),
    )
    assert aot_build._spec_manifest_fingerprint(s_slot_fp4_alt, root=fake_root) != fp_slot_fp4_base

    # 4. Editing transitive global `_fake_1d` in `build/manifest.py` referenced by closures busts fingerprint.
    m_base_path = fake_root / "build" / "manifest.py"
    m_base_orig = m_base_path.read_text(encoding="utf-8")
    m_base_edited = m_base_orig.replace(
        "return cute.runtime.make_fake_compact_tensor(dtype, (sym,), assumed_align=align_bytes)",
        "return cute.runtime.make_fake_compact_tensor(dtype, (sym,), assumed_align=align_bytes * 2)",
        1,
    )
    assert m_base_edited != m_base_orig
    m_base_path.write_text(m_base_edited, encoding="utf-8")
    assert aot_build._spec_manifest_fingerprint(s_slot_fp4, root=fake_root) != fp_slot_fp4_base
    m_base_path.write_text(m_base_orig, encoding="utf-8")

    # 5. Editing unrelated `build/manifest_attn.py` MUST STILL NOT change SM100 Dense GEMM fingerprint!
    attn_path = fake_root / "build" / "manifest_attn.py"
    attn_path.write_text(attn_path.read_text(encoding="utf-8") + "\n_UNRELATED_ATTN_EDIT = 999\n", encoding="utf-8")
    assert aot_build._spec_manifest_fingerprint(s_peak, root=fake_root) == fp_peak_base
    assert aot_build._spec_manifest_fingerprint(s_slot_fp4, root=fake_root) == fp_slot_fp4_base

    # 6. functools.partial args/keywords/func and function __defaults__/__kwdefaults__ sensitivity.
    def _base_partial_helper(c, k, scale=1, *, pdl=True):
        return (scale, pdl)

    def _make_with_defaults(default_align: int, default_pdl: bool):
        def _inner(c, k, align=default_align, *, pdl=default_pdl):
            return (align, pdl)

        return _inner

    def _mk_spec(fn):
        return SimpleNamespace(
            name="synth_k",
            module="kernels.sm100.bs_gemm",
            fn="synth_k",
            family="dense",
            tuning_family="dense_mxfp8",
            route_fields=("pdl_enabled",),
            reg_cap=168,
            workspace_formula="0",
            make_fake_args=fn,
        )

    fp_p1 = aot_build._spec_manifest_fingerprint(_mk_spec(functools.partial(_base_partial_helper, 1, pdl=True)), root=fake_root)
    fp_p2 = aot_build._spec_manifest_fingerprint(_mk_spec(functools.partial(_base_partial_helper, 2, pdl=True)), root=fake_root)
    fp_p3 = aot_build._spec_manifest_fingerprint(_mk_spec(functools.partial(_base_partial_helper, 1, pdl=False)), root=fake_root)
    fp_p4 = aot_build._spec_manifest_fingerprint(
        _mk_spec(functools.partial(manifest_sm100._with_pdl_arg, manifest_sm100._sm100_peak_args)), root=fake_root
    )
    assert len({fp_p1, fp_p2, fp_p3, fp_p4}) == 4

    # Editing `_sm100_peak_args` also busts a `functools.partial` that captures it in `partial.args`.
    m100_path.write_text(edited_peak, encoding="utf-8")
    fp_p4_after = aot_build._spec_manifest_fingerprint(
        _mk_spec(functools.partial(manifest_sm100._with_pdl_arg, manifest_sm100._sm100_peak_args)), root=fake_root
    )
    assert fp_p4_after != fp_p4
    m100_path.write_text(m100_orig, encoding="utf-8")

    fp_d1 = aot_build._spec_manifest_fingerprint(_mk_spec(_make_with_defaults(16, True)), root=fake_root)
    fp_d2 = aot_build._spec_manifest_fingerprint(_mk_spec(_make_with_defaults(32, True)), root=fake_root)
    fp_d3 = aot_build._spec_manifest_fingerprint(_mk_spec(_make_with_defaults(16, False)), root=fake_root)
    assert len({fp_d1, fp_d2, fp_d3}) == 3


def test_gate6_rejects_stripped_bundle_seal_unconditionally(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for NB-1: Gate 6 must fail when `bundle_seal` is stripped from `kernels_meta*.json`."""
    import build.gates as gates_mod

    fake_lib = tmp_path / "_lib"
    fake_lib.mkdir()
    (fake_lib / "libfso_kernels_sm120a.so").write_bytes(b"FAKE-SO")
    fake_meta = fake_lib / "kernels_meta.json"
    fake_meta.write_text(
        json.dumps(
            {
                "arch": "sm_120a",
                "so_file": "libfso_kernels_sm120a.so",
                "kernels": {},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(gates_mod, "LIB_DIR", fake_lib)
    monkeypatch.setattr(gates_mod, "TUNED_FILES", ((tmp_path / "sm120a.json", fake_meta),))
    monkeypatch.setattr(gates_mod.shutil, "which", lambda _name: "/usr/bin/cuobjdump")
    ok, detail = gates_mod.gate_binary_cubins()
    assert not ok
    assert "incomplete or missing bundle seal fields" in detail
