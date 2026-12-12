"""CPU-only unit tests for core runtime, clean import, ArchDispatcher, buffers, routing, tuned/*.json, and _ops/ structure."""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fish_scales_ops._core import buffers, config as cfg_mod, device_ctx, loader, routing
from tests.utils import arch as arch_utils
from tests.utils import bench as bench_utils
from tests.utils import check as check_utils

pytestmark = pytest.mark.cpu

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_DIR = _REPO_ROOT / "python"
_TUNED_DIR = _REPO_ROOT / "tuned"


def _subproc_env_cpu() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    pp = env.get("PYTHONPATH", "")
    parts = [p for p in pp.split(os.pathsep) if p] if pp else []
    if str(_PYTHON_DIR) not in parts:
        parts.insert(0, str(_PYTHON_DIR))
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def test_clean_import_no_cutlass_no_tvm_no_cuda_init() -> None:
    """Fresh subprocess with CUDA_VISIBLE_DEVICES='' verifies zero runtime leaks or CUDA init."""
    code = r"""
import sys
import torch
import fish_scales_ops as fso

assert "cutlass" not in sys.modules, f"cutlass leaked at import: {sys.modules.get('cutlass')}"
assert "tvm_ffi" not in sys.modules, f"tvm_ffi leaked at import: {sys.modules.get('tvm_ffi')}"
assert not torch.cuda.is_initialized(), "CUDA initialized during import fish_scales_ops"

assert fso.__all__ == ["dense", "moe", "attention", "compat", "build_info"], fso.__all__
bi1 = fso.build_info()
bi2 = fso.build_info()
assert bi1 == bi2 and bi1 is not bi2
for key in ("version", "torch", "backend", "arch_list"):
    assert key in bi1, f"missing build_info key {key}"

# Lazy comm submodule must also remain clean on CPU.
comm_mod = fso.comm
assert comm_mod.supported() is False
assert "cutlass" not in sys.modules
assert "tvm_ffi" not in sys.modules
assert not torch.cuda.is_initialized()

# Verify all 55 raw ops + 4 custom ops are registered in torch.ops.fish_scales_ops.
from fish_scales_ops._ops.register import _HOST_QUERY_SPECS, _CUDA_RAW_SPECS
assert len(_HOST_QUERY_SPECS) == 8
assert len(_CUDA_RAW_SPECS) == 47
for name, _schema, _fn in (*_HOST_QUERY_SPECS, *_CUDA_RAW_SPECS):
    assert hasattr(torch.ops.fish_scales_ops, name), f"missing raw op {name}"
for custom_name in ("dense_linear", "dense_linear_quantized", "dense_quantize_activation", "moe_layer"):
    assert hasattr(torch.ops.fish_scales_ops, custom_name), f"missing custom op {custom_name}"
print("CLEAN_IMPORT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=_subproc_env_cpu(),
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"clean import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CLEAN_IMPORT_OK" in proc.stdout


def test_arch_dispatcher_lazy_and_unsupported_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ArchDispatcher is lazy at init, caches per device index, and rejects unsupported arches."""
    instantiated: list[tuple[str, int]] = []

    class _Base:
        def __init__(self, ctx: device_ctx.DeviceContext) -> None:
            self.ctx = ctx

    class _Sm9(_Base):
        def __init__(self, ctx: device_ctx.DeviceContext) -> None:
            super().__init__(ctx)
            instantiated.append(("sm9", ctx.device_index))

    class _Sm10(_Base):
        def __init__(self, ctx: device_ctx.DeviceContext) -> None:
            super().__init__(ctx)
            instantiated.append(("sm10", ctx.device_index))

    class _Sm12(_Base):
        def __init__(self, ctx: device_ctx.DeviceContext) -> None:
            super().__init__(ctx)
            instantiated.append(("sm12", ctx.device_index))

    disp = device_ctx.ArchDispatcher("demo_op", {9: _Sm9, 10: _Sm10, 12: _Sm12})
    assert instantiated == []

    # On CPU host without monkeypatch, CPU device raises NotImplementedError cleanly.
    if not torch.cuda.is_available():
        with pytest.raises(NotImplementedError, match="unsupported architecture"):
            disp.get(torch.device("cpu"))

    fake_ctxs = {
        0: device_ctx.DeviceContext(0, 12, 0, 170, 101376, "Fake RTX 5090"),
        1: device_ctx.DeviceContext(1, 9, 0, 132, 232448, "Fake H200"),
        2: device_ctx.DeviceContext(2, 10, 3, 148, 232448, "Fake B300"),
        3: device_ctx.DeviceContext(3, 8, 0, 108, 166912, "Fake A100"),
    }
    monkeypatch.setattr(device_ctx, "get_device_ctx", lambda dev=None: fake_ctxs[0 if dev is None else (dev.index if isinstance(dev, torch.device) else int(dev))])

    a0 = disp.get(torch.device("cuda", 0))
    a0_again = disp.get(torch.device("cuda", 0))
    assert a0 is a0_again
    assert isinstance(a0, _Sm12)
    assert instantiated == [("sm12", 0)]

    a1 = disp.get(torch.device("cuda", 1))
    a2 = disp.get(torch.device("cuda", 2))
    assert isinstance(a1, _Sm9)
    assert isinstance(a2, _Sm10)
    assert instantiated == [("sm12", 0), ("sm9", 1), ("sm10", 2)]

    with pytest.raises(NotImplementedError, match="sm_80"):
        disp.get(torch.device("cuda", 3), op_name="custom_op_label")

    disp_rt = device_ctx.ArchDispatcher("rt_op", {12: _Sm12}, err_cls=RuntimeError)
    with pytest.raises(RuntimeError, match="unsupported architecture"):
        disp_rt.get(torch.device("cuda", 3))

    disp.clear_cache()
    a0_rebuilt = disp.get(torch.device("cuda", 0))
    assert a0_rebuilt is not a0
    assert instantiated[-1] == ("sm12", 0)


def test_arch_utils_cpu_safety() -> None:
    """tests/utils/arch.py queries must never trigger CUDA errors on CPU hosts."""
    sm = arch_utils.current_sm_major()
    lbl = arch_utils.current_arch_label()
    cnt = arch_utils.gpu_count()
    assert isinstance(sm, int) and sm >= 0
    assert isinstance(lbl, str) and len(lbl) > 0
    assert isinstance(cnt, int) and cnt >= 0
    if not torch.cuda.is_available():
        assert sm == 0
        assert lbl == "no CUDA device"
        assert cnt == 0
        assert not arch_utils.has_arch(9, 10, 12)


def test_buffers_dummy_and_streamk_capture_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _core/buffers.py caching, sizing, and capture-mode cache isolation on CPU."""
    monkeypatch.setattr(buffers, "_DUMMY_CACHE", {})
    monkeypatch.setattr(buffers, "_SK_FLAGS_CACHE", {})

    capturing = [False]
    stream_id = [1001]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: SimpleNamespace(cuda_stream=stream_id[0]))

    cpu = torch.device("cpu")

    # Eager mode caches per (dev_idx, shape, dtype).
    u16_a = buffers.dummy_u16(cpu)
    u16_b = buffers.dummy_u16(cpu)
    assert u16_a is u16_b and u16_a.dtype == torch.uint16 and tuple(u16_a.shape) == (1,)
    assert buffers.dummy_bf16_1d(cpu).dtype == torch.bfloat16
    assert tuple(buffers.dummy_bf16_2d(cpu).shape) == (1, 1)
    assert buffers.dummy_f32(cpu).dtype == torch.float32
    assert buffers.dummy_i32(cpu).dtype == torch.int32

    # Capture mode must return a fresh tensor and never overwrite global cache.
    capturing[0] = True
    u16_cap1 = buffers.dummy_u16(cpu)
    assert u16_cap1 is u16_a  # hit existing eager entry
    f32_cap1 = buffers.dummy_tensor(cpu, torch.float32, (2, 3))
    f32_cap2 = buffers.dummy_tensor(cpu, torch.float32, (2, 3))
    assert f32_cap1 is not f32_cap2
    assert (0, (2, 3), torch.float32) not in buffers._DUMMY_CACHE

    # Stream-K flags: eager caches & grows, distinct streams isolate, capture never caches.
    capturing[0] = False
    f_small = buffers.streamk_flags_i32(cpu, 16)
    assert f_small.dtype == torch.int32 and int(f_small.numel()) == 512 and bool((f_small == 0).all())
    assert buffers.streamk_flags_i32(cpu, 256) is f_small

    f_large = buffers.streamk_flags_i32(cpu, 1024)
    assert f_large is not f_small and int(f_large.numel()) == 1024

    stream_id[0] = 2002
    f_other_stream = buffers.streamk_flags_i32(cpu, 64)
    assert f_other_stream is not f_large and int(f_other_stream.numel()) == 512

    capturing[0] = True
    cache_snapshot = dict(buffers._SK_FLAGS_CACHE)
    f_cap1 = buffers.streamk_flags_i32(cpu, 32)
    f_cap2 = buffers.streamk_flags_i32(cpu, 32)
    assert f_cap1 is not f_cap2
    assert int(f_cap1.numel()) == 32
    assert buffers._SK_FLAGS_CACHE == cache_snapshot


def test_routing_priority_and_knobs(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify batch_invariant > force_route > auto priority and routing helper rules."""
    def _reset_cfg(**env_updates: str) -> None:
        for k in (
            "FSO_BATCH_INVARIANT",
            "FSO_GATHER_QUANT_ONCE",
            "FSO_SMALLM_ROUTE",
            "FSO_DISABLE_PDL",
            "FSO_FORCE_KSPLIT",
        ):
            monkeypatch.delenv(k, raising=False)
        for k, v in env_updates.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr(cfg_mod, "_CFG", None)
        monkeypatch.setattr(routing, "_BI_FORCE_WARNED", False)

    # 1. FSO_BATCH_INVARIANT=1 overrides force_route on sm_90 with warning.
    _reset_cfg(FSO_BATCH_INVARIANT="1")
    bi, force = routing.resolve_force_and_bi({"batch_invariant": 0, "force_route": 2}, arch_major=9)
    assert (bi, force) == (1, -1)
    err = capsys.readouterr().err
    assert "FSO_BATCH_INVARIANT=1 overrides forced route" in err

    # On sm_120, FSO_BATCH_INVARIANT env only applies on sm_90 (0.3.0 parity), unless tuned sets batch_invariant=1.
    bi12, force12 = routing.resolve_force_and_bi({"batch_invariant": 0, "force_route": 1}, arch_major=12)
    assert (bi12, force12) == (0, 1)

    bi_cfg, force_cfg = routing.resolve_force_and_bi({"batch_invariant": 1, "force_route": 1}, arch_major=12)
    assert (bi_cfg, force_cfg) == (1, -1)

    # 2. force_override >= 0 overrides family_cfg force_route, else auto (-1).
    _reset_cfg()
    assert routing.resolve_force_and_bi({"batch_invariant": 0, "force_route": 3}, force_override=1, arch_major=12) == (0, 1)
    assert routing.resolve_force_and_bi({"batch_invariant": 0, "force_route": 3}, force_override=-1, arch_major=12) == (0, 3)
    assert routing.resolve_force_and_bi({"batch_invariant": 0, "force_route": -1}, force_override=-1, arch_major=12) == (0, -1)

    # 3. quant_grid_bound & quant_gather_scatter_mode.
    ctx12 = device_ctx.DeviceContext(0, 12, 0, 170, 101376, "RTX 5090")
    ctx9 = device_ctx.DeviceContext(0, 9, 0, 132, 232448, "H200")
    assert routing.quant_grid_bound(8, ctx12) == 1
    q12 = loader.get_tuning_table(12)["families"]["quant"]
    flat12 = 170 * 6 * int(q12["flat_max_waves"])
    assert routing.quant_grid_bound(100_000, ctx12) == 100_000 // 8  # <= flat_cap
    assert routing.quant_grid_bound(flat12 * 8 + 8, ctx12) == 170 * 6 * int(q12["stride_waves"])  # > flat_cap
    assert routing.quant_grid_bound(200_000, ctx9) == 132 * 8 * 4

    assert routing.quant_gather_scatter_mode(16, 1, 8, ctx12) == 0  # topk < 2 -> pair space
    _reset_cfg(FSO_GATHER_QUANT_ONCE="0")
    assert routing.quant_gather_scatter_mode(1024, 8, 16, ctx12) == 0
    _reset_cfg(FSO_GATHER_QUANT_ONCE="1")
    assert routing.quant_gather_scatter_mode(4, 2, 4, ctx12) == 1

    # 4. select_dense_family.
    _reset_cfg()
    assert routing.select_dense_family(1, 2560, 4096, bf16x=True, quantized=True, ctx=ctx12) == "sm120.mxfp8"
    assert routing.select_dense_family(1, 2560, 4096, bf16x=True, quantized=False, ctx=ctx12) == "sm120.smallm"
    assert routing.select_dense_family(128, 2560, 4096, bf16x=True, quantized=False, ctx=ctx12) == "sm120.mxfp8"
    _reset_cfg(FSO_SMALLM_ROUTE="off")
    assert routing.select_dense_family(1, 2560, 4096, bf16x=True, quantized=False, ctx=ctx12) == "sm120.mxfp8"
    _reset_cfg(FSO_SMALLM_ROUTE="on")
    assert routing.select_dense_family(64, 2560, 4096, bf16x=False, quantized=False, ctx=ctx12) == "sm120.smallm"


def test_tuned_json_schemas_valid() -> None:
    """Validate tuned/sm90a.json, tuned/sm100.json, and tuned/sm120a.json schemas."""
    expected_files = {
        9: _TUNED_DIR / "sm90a.json",
        10: _TUNED_DIR / "sm100.json",
        12: _TUNED_DIR / "sm120a.json",
    }
    required_families = {
        "quant": ("scatter_min_waves", "flat_max_waves", "stride_waves", "pdl_enabled", "force_route"),
        "dense_mxfp8": (
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        "dense_smallm": (
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        "dense_bsfp8": (
            "splitk_min_k_blocks",
            "splitk_max_s",
            "splitk_tile_ratio_num",
            "splitk_tile_ratio_den",
            "raster_swizzle_log2",
            "batch_invariant",
            "force_route",
            "pdl_enabled",
        ),
        "moe_grouped": ("decode_m_gate", "group_order", "group_block", "batch_invariant", "force_route", "pdl_enabled"),
        "attention": ("decode_split_target_waves", "prefill_tile_order", "batch_invariant", "force_route", "pdl_enabled"),
    }

    for major, json_path in expected_files.items():
        assert json_path.is_file(), f"Missing tuned file {json_path}"
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        loaded = loader.get_tuning_table(major)
        assert raw == loaded

        assert raw.get("schema_version") == 1
        prov = raw.get("provenance", {})
        for pk in ("git_commit", "arch", "device", "measured_at"):
            assert isinstance(prov.get(pk), str) and len(prov[pk]) > 0, f"{json_path}: bad provenance.{pk}"

        host_sel = raw.get("host_family_select", {})
        assert isinstance(host_sel.get("smallm_m_max"), int) and host_sel["smallm_m_max"] > 0
        assert isinstance(host_sel.get("fused_combine_slab_bytes"), int) and host_sel["fused_combine_slab_bytes"] > 0

        fams = raw.get("families", {})
        for fam_name, keys in required_families.items():
            assert fam_name in fams, f"{json_path}: missing family {fam_name}"
            fcfg = fams[fam_name]
            for k in keys:
                assert k in fcfg, f"{json_path}: missing {fam_name}.{k}"
                assert isinstance(fcfg[k], int), f"{json_path}: {fam_name}.{k} must be int"


def _discover_dispatchers_in_package(pkg_name: str) -> list[tuple[str, device_ctx.ArchDispatcher]]:
    pkg = importlib.import_module(pkg_name)
    found: list[tuple[str, device_ctx.ArchDispatcher]] = []
    seen_ids: set[int] = set()
    mods = [pkg]
    if hasattr(pkg, "__path__"):
        for entry in sorted(Path(pkg.__path__[0]).glob("*.py")):
            if entry.name == "__init__.py":
                continue
            mods.append(importlib.import_module(f"{pkg_name}.{entry.stem}"))
    for mod in mods:
        for attr, val in vars(mod).items():
            if isinstance(val, device_ctx.ArchDispatcher) and id(val) not in seen_ids:
                seen_ids.add(id(val))
                found.append((f"{mod.__name__}.{attr}", val))
            elif inspect.isclass(val) and val.__module__.startswith(pkg_name):
                for cls_attr, cls_val in vars(val).items():
                    if isinstance(cls_val, device_ctx.ArchDispatcher) and id(cls_val) not in seen_ids:
                        seen_ids.add(id(cls_val))
                        found.append((f"{val.__module__}.{val.__name__}.{cls_attr}", cls_val))
    return found


def test_ops_families_base_subclass_inheritance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Base/Subclass ArchDispatcher hierarchy across all 5 _ops/ families."""
    families = ("quant", "dense", "moe", "attention", "comm")
    available = [
        fam for fam in families if importlib.util.find_spec(f"fish_scales_ops._ops.{fam}") is not None
    ]
    if not available:
        pytest.skip("Refactored _ops/{quant,dense,moe,attention,comm} packages not yet present on this branch snapshot")

    assert set(available) == set(families), f"Partial _ops/ refactor detected: present={available}"

    # Verify unsupported arch raises NotImplementedError across every dispatcher.
    monkeypatch.setattr(
        device_ctx,
        "get_device_ctx",
        lambda dev=None: device_ctx.DeviceContext(99, 8, 0, 108, 166912, "Fake SM80"),
    )

    for fam in families:
        pkg_name = f"fish_scales_ops._ops.{fam}"
        dispatchers = _discover_dispatchers_in_package(pkg_name)
        assert dispatchers, f"{pkg_name} exposes zero ArchDispatcher instances"

        for disp_name, disp in dispatchers:
            assert disp._registry, f"{disp_name} has empty _registry"
            classes = list(disp._registry.values())
            for major, cls in disp._registry.items():
                assert major in (9, 10, 12), f"{disp_name}: unexpected arch major {major}"
                assert inspect.isclass(cls), f"{disp_name}: {cls!r} is not a class"

            # Common Base class (more specific than object) shared across registered subclasses.
            common_mros = [set(inspect.getmro(c)) - {object} for c in classes]
            shared_bases = set.intersection(*common_mros)
            family_bases = {
                b for b in shared_bases if b.__module__.startswith(pkg_name) and b not in set(classes)
            }
            if len(classes) == 1:
                # Single-arch family (e.g. comm): concrete subclass must still inherit from a Base in pkg_name.
                single_mro = [
                    b for b in inspect.getmro(classes[0])[1:] if b is not object and b.__module__.startswith(pkg_name)
                ]
                assert single_mro, f"{disp_name}: {classes[0]} does not inherit from a Base class in {pkg_name}"
            else:
                assert family_bases, (
                    f"{disp_name}: subclasses {classes} do not share a distinct Base class inside {pkg_name}"
                )

            with pytest.raises((NotImplementedError, RuntimeError)):
                disp.get(torch.device("cuda", 99))


def test_utils_check_and_bench_cpu_invariants() -> None:
    """Validate check.py metrics/assertions and bench.py sanity alarms / formatting on CPU."""
    a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
    b = a.clone()
    check_utils.assert_close(a, b, dtype="bf16", bit_exact=True)
    assert check_utils.max_bf16_ulp(a, b) == 0
    assert check_utils.cosine_sim(a, b) == pytest.approx(1.0, abs=1e-6)
    assert check_utils.rel_l2(a, b) == pytest.approx(0.0, abs=1e-7)

    # -0.0 vs +0.0 differs in raw bit pattern.
    pos0 = torch.tensor([0.0], dtype=torch.bfloat16)
    neg0 = torch.tensor([-0.0], dtype=torch.bfloat16)
    assert check_utils.max_bf16_ulp(pos0, neg0) == 0
    with pytest.raises(AssertionError, match="not bit-exact"):
        check_utils.assert_bit_exact(neg0, pos0)

    # Mandatory finiteness check.
    bad = torch.tensor([1.0, float("nan")], dtype=torch.float32)
    with pytest.raises(AssertionError, match="non-finite"):
        check_utils.assert_close(bad, torch.ones(2))

    # bench.py: l2_hot MUST force mbu_spec_pct and mbu_copy_floor_pct to None.
    spec = bench_utils.GPU_SPECS["sm_120a"]
    hot_res = bench_utils.BenchResult(
        workload="hot_op",
        us=10.0,
        nbytes=10e6,
        l2_hot=True,
        gpu_spec=spec,
        copy_floor_gbps=1600.0,
    )
    assert hot_res.gbps == pytest.approx(1000.0)
    assert hot_res.mbu_spec_pct is None
    assert hot_res.mbu_copy_floor_pct is None

    # Physical Sanity Alarm check (>95% live MFU or >100% copy-floor MBU).
    alarm_mfu = bench_utils.BenchResult(
        workload="impossible_mfu",
        us=1.0,
        flops=1000.0 * 1e6,  # 1000 TFLOPS
        gpu_spec=spec,
        live_sm_mhz=2407.0,
    )
    assert alarm_mfu.mfu_live_pct is not None and alarm_mfu.mfu_live_pct > 95.0
    assert len(alarm_mfu.sanity_warnings()) == 1
    with pytest.raises(AssertionError, match="PHYSICAL SANITY ALARM"):
        alarm_mfu.check_physical_sanity(raise_on_alarm=True)

    alarm_mbu = bench_utils.BenchResult(
        workload="impossible_mbu",
        us=1.0,
        nbytes=2000.0 * 1e3,  # 2000 GB/s
        l2_hot=False,
        gpu_spec=spec,
        copy_floor_gbps=1600.0,
    )
    assert alarm_mbu.mbu_copy_floor_pct == pytest.approx(125.0)
    assert len(alarm_mbu.sanity_warnings()) == 1

    # Cold rotations must hit target_mult * l2_bytes.
    r = bench_utils.compute_cold_rotations(32 * 1024 * 1024, spec.l2_bytes, target_mult=3.0)
    assert r == 9

    # Issue 3-column table format check.
    tbl = bench_utils.format_issue_comparison_table([
        ("dense_1x2560x4096", "1450 GB/s", "1580 GB/s"),
    ])
    lines = tbl.splitlines()
    assert lines[0].startswith("| Workload") and "0.3.0" in lines[0] and "V2" in lines[0]
    assert lines[0].count("|") == 4

    # bench.py must NEVER invoke flock or gpulock in code (AST string/name check excluding docstrings).
    import ast

    bench_src = Path(bench_utils.__file__).read_text(encoding="utf-8")
    tree = ast.parse(bench_src)
    docstring_nodes = {
        ast.get_docstring(n, clean=False)
        for n in ast.walk(tree)
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value not in docstring_nodes:
            assert "gpulock" not in node.value and "flock" not in node.value, (
                f"bench.py must not invoke flock/gpulock: {node.value!r}"
            )
        elif isinstance(node, ast.Name):
            assert "gpulock" not in node.id and "flock" not in node.id
