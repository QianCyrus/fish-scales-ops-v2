"""CPU-only tests for P0-4 3-Layer Gate 7 (Static + Dynamic Dispatch + Justification Completeness)."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

import build.aot_build as aot_build
import build.gates as gates_mod
from fish_scales_ops._core.device_ctx import DeviceContext
from fish_scales_ops._ops.dense import sm100 as d100

pytestmark = pytest.mark.cpu


def test_sm100_dead_cubins_pruned_and_r6_folded_directly() -> None:
    specs = aot_build._load_arch_kernels("sm_100f")
    names = {s.name for s in specs}
    assert len(specs) == len(names) == 180
    assert "repack_ue8m0_per_row_sm100" not in names
    assert "repack_ue8m0_atom128x4_sm100" in names
    assert "sm100_peak_256x128_c2x4_clc_nm_id" not in names

    # Verify the former R6 cell (mlp_dn M=2048, N=2560, K=9728) routes directly to sm100_peak_256x192_c2x1_id.
    ctx = DeviceContext(0, 10, 3, 148, 232448, "NVIDIA B300")
    kname, kind, mac = d100._sm100_pick_dense_kernel(2048, 2560, 9728, False, ctx)
    assert (kname, kind, mac) == ("sm100_peak_256x192_c2x1_id", "peak", 74)
    # Also verify _sm100_pick_dense_kernel_base directly returns sm100_peak_256x192_c2x1_id (not shadowed).
    bk, bkind, bmac = d100._sm100_pick_dense_kernel_base(2048, 2560, 9728, False, ctx)
    assert (bk, bkind, bmac) == ("sm100_peak_256x192_c2x1_id", "peak", 74)


def test_all_sm100_dense_mxfp4_variants_are_reachable() -> None:
    from build.manifest_sm100 import SM100_DENSE_SPECS

    packed = {s.name for s in SM100_DENSE_SPECS if s.name.endswith("_fp4")}
    assert len(packed) == 41
    assert sum(name.startswith("sm100_sk_") for name in packed) == 16
    assert sum(name.startswith("sm100_sp_") for name in packed) == 8
    assert sum(name.startswith("sm100_peak_") for name in packed) == 14
    assert sum(name.startswith("sm100_qout_") for name in packed) == 3
    assert packed <= gates_mod._gate7_dynamic_sweep_sm100()


def test_gate7_3layer_passes_cleanly() -> None:
    ok, msg = gates_mod.gate_manifest_reachability()
    assert ok, f"3-Layer Gate 7 failed:\n{msg}"
    assert "L1_static_dead=0" in msg
    assert "uncovered=0" in msg
    assert "sm_100f: 180 manifest kernels" in msg
    assert "sm_120a: 155 manifest kernels" in msg


def test_gate7_layer2_catches_dynamically_shadowed_dense_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control: a kernel referenced statically (passes L1) but shadowed at dispatch MUST fail L2."""
    real_load = aot_build._load_arch_kernels
    real_collect = gates_mod._collect_arch_reachability
    shadowed = "sm100_peak_256x128_c2x4_clc_nm_id"

    def _patched_load(arch: str):
        specs = list(real_load(arch))
        if arch == "sm_100f":
            specs.append(SimpleNamespace(name=shadowed, family="dense"))
        return tuple(specs)

    def _patched_collect(pkg_root, arch: str):
        lits, pats = real_collect(pkg_root, arch)
        if arch == "sm_100f":
            lits = set(lits) | {shadowed}  # Passes L1 static literal check!
        return lits, pats

    monkeypatch.setattr(aot_build, "_load_arch_kernels", _patched_load)
    monkeypatch.setattr(gates_mod, "_collect_arch_reachability", _patched_collect)

    ok, msg = gates_mod.gate_manifest_reachability()
    assert not ok, "Gate 7 Layer 2 MUST fail on dynamically shadowed dense kernel!"
    assert f"L2_SHADOWED_OR_UNCOVERED:sm_100f:{shadowed}" in msg, msg


def test_gate7_layer3_rejects_stale_and_forbidden_dense_justifications(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Stale justification entry for a removed kernel -> rejected.
    bad_stale = copy.deepcopy(gates_mod._GATE7_LAYER3_JUSTIFICATIONS)
    bad_stale["sm_100f"]["repack_ue8m0_per_row_sm100"] = ("direct_1to1_op", "stale entry")
    monkeypatch.setattr(gates_mod, "_GATE7_LAYER3_JUSTIFICATIONS", bad_stale)
    ok_s, msg_s = gates_mod.gate_manifest_reachability()
    assert not ok_s and "L3_STALE:sm_100f:repack_ue8m0_per_row_sm100" in msg_s, msg_s

    # 2. Dense selector kernel attempting to hide in Layer 3 -> rejected.
    bad_dense = copy.deepcopy(gates_mod._GATE7_LAYER3_JUSTIFICATIONS)
    bad_dense["sm_100f"]["sm100_peak_256x192_c2x1_id"] = ("direct_1to1_op", "should be L2")
    monkeypatch.setattr(gates_mod, "_GATE7_LAYER3_JUSTIFICATIONS", bad_dense)
    ok_d, msg_d = gates_mod.gate_manifest_reachability()
    assert not ok_d and "L3_FORBIDDEN_DENSE:sm_100f:sm100_peak_256x192_c2x1_id" in msg_d, msg_d
