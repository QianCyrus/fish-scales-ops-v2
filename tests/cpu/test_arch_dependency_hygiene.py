"""CPU-only AST & runtime hygiene tests enforcing strict FSO dependency direction and narrow Bases."""
from __future__ import annotations

import ast
import importlib
import inspect
import pathlib

import pytest

from fish_scales_ops._core.device_ctx import ArchDispatcher, DeviceContext
from fish_scales_ops._ops.attention.capabilities import (
    PagedDecodeCapable,
    PagedPrefillCapable,
    PrefillCapable,
)
from fish_scales_ops._ops.attention.sm90 import DecodeSM90
from fish_scales_ops._ops.attention.sm100 import DecodeSM100
from fish_scales_ops._ops.attention.sm120 import DecodeSM120, PagedPrefillSM120, PrefillSM120
from fish_scales_ops._ops.comm.capabilities import (
    P2PAllReduceCapable,
    P2PMoeCombineCapable,
    P2PRMSNormCapable,
)
from fish_scales_ops._ops.comm.sm120 import CommSM120
from fish_scales_ops._ops.dense.capabilities import (
    DenseBF16XCapable,
    DenseMXFP8Capable,
    DensePlannable,
    DenseQXCapable,
    DenseRMSNormCapable,
)
from fish_scales_ops._ops.dense.sm90 import DenseSM90
from fish_scales_ops._ops.dense.sm100 import DenseSM100
from fish_scales_ops._ops.dense.sm120 import DenseSM120
from fish_scales_ops._ops.gdn.capabilities import GdnConv1DCapable, GdnDecodeCapable
from fish_scales_ops._ops.gdn.sm100 import GdnSM100
from fish_scales_ops._ops.moe.capabilities import (
    CompactRouting,
    FusedCombine,
    SharedExpert,
    SharedExpertCapable,
    SlotRouting,
    SortedRouting,
)
from fish_scales_ops._ops.moe.sm90 import MoESM90
from fish_scales_ops._ops.moe.sm100 import MoESM100
from fish_scales_ops._ops.moe.sm120 import MoESM120
from fish_scales_ops._ops.quant.capabilities import HopperQuantCapable, MXFP8QuantCapable
from fish_scales_ops._ops.quant.sm90 import QuantSM90
from fish_scales_ops._ops.quant.sm100 import QuantSM100
from fish_scales_ops._ops.quant.sm120 import QuantSM120

pytestmark = pytest.mark.cpu

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_PKG_ROOT = _REPO_ROOT / "python" / "fish_scales_ops"
_CORE_DIR = _PKG_ROOT / "_core"
_OPS_DIR = _PKG_ROOT / "_ops"
_ALL_FAMILIES = ("quant", "dense", "moe", "attention", "comm", "gdn")


def _import_targets(py_file: pathlib.Path) -> list[tuple[int, str]]:
    """Return `(lineno, module_or_target)` for all import statements in `py_file`."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level
            mod = node.module or ""
            found.append((node.lineno, f"{prefix}{mod}"))
            for alias in node.names:
                found.append((node.lineno, f"{prefix}{mod}.{alias.name}"))
    return found


def test_core_never_imports_ops() -> None:
    """Strict dependency rule: `_core/*` MUST NEVER import `_ops`."""
    violations: list[str] = []
    for py_file in sorted(_CORE_DIR.rglob("*.py")):
        for lineno, target in _import_targets(py_file):
            if "_ops" in target.split("."):
                violations.append(f"{py_file.relative_to(_REPO_ROOT)}:{lineno} imports {target!r}")
    assert not violations, "Dependency violation (_core -> _ops):\n" + "\n".join(violations)


def test_base_never_imports_arch_subclasses_or_registry() -> None:
    """Strict dependency rule: `_ops/*/base.py` MUST NEVER import `sm90`, `sm100`, `sm120`, or `registry`."""
    forbidden = {"sm90", "sm100", "sm120", "registry"}
    violations: list[str] = []
    for fam in _ALL_FAMILIES:
        base_py = _OPS_DIR / fam / "base.py"
        assert base_py.is_file(), f"Missing {base_py}"
        for lineno, target in _import_targets(base_py):
            parts = {p for p in target.split(".") if p}
            bad = parts & forbidden
            if bad:
                violations.append(f"{base_py.relative_to(_REPO_ROOT)}:{lineno} imports {target!r} (forbidden: {sorted(bad)})")
    assert not violations, "Dependency violation (Base -> arch subclass/registry):\n" + "\n".join(violations)


def test_no_concrete_sm_subclass_isinstance_checks() -> None:
    """Verify no module under `fish_scales_ops` uses `isinstance(x, *SM{90,100,120})` checks."""
    violations: list[str] = []
    for py_file in sorted(_PKG_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "isinstance"
                and len(node.args) >= 2
            ):
                type_arg = node.args[1]
                for sub in ast.walk(type_arg):
                    if isinstance(sub, ast.Name) and any(
                        sub.id.endswith(sfx) for sfx in ("SM90", "SM100", "SM120")
                    ):
                        violations.append(
                            f"{py_file.relative_to(_REPO_ROOT)}:{node.lineno} checks isinstance(..., {sub.id})"
                        )
    assert not violations, "Use capability Protocols instead of concrete SM subclass checks:\n" + "\n".join(violations)


def test_all_six_ops_families_have_registry_capabilities_and_arch_dispatcher() -> None:
    """All 6 `_ops/` families (including `gdn`) use the unified `base.py` + `capabilities.py` + `registry.py` + `ArchDispatcher` layout."""
    for fam in _ALL_FAMILIES:
        fam_dir = _OPS_DIR / fam
        for fname in ("__init__.py", "base.py", "capabilities.py", "registry.py"):
            assert (fam_dir / fname).is_file(), f"_ops/{fam} missing {fname}"
        reg_mod = importlib.import_module(f"fish_scales_ops._ops.{fam}.registry")
        dispatchers = [
            v for v in vars(reg_mod).values() if isinstance(v, ArchDispatcher)
        ]
        assert dispatchers, f"_ops/{fam}/registry.py exposes zero ArchDispatcher instances"
        for disp in dispatchers:
            assert disp._registry, f"_ops/{fam}/registry.py has empty ArchDispatcher"


def test_base_not_implemented_error_counts_dramatically_reduced() -> None:
    """Verify `Base` classes are stripped of arch-specific `NotImplementedError` stub bloat."""
    # Before P1 refactor: total was 51 (dense:1+6 stubs, quant:12, moe:20, attention:10, comm:6, gdn:2).
    max_allowed = {
        "dense": 0,      # was 1 (+ 6 refusal stubs)
        "quant": 0,      # was 12
        "gdn": 0,        # was 2
        "comm": 1,       # was 6 (only world_size!=2 validation remains)
        "moe": 2,        # was 20 (0 inside class MoEBase; only 2 module-level validators)
        "attention": 7,  # was 10 (0 in _launch; only input-contract guards)
    }
    total = 0
    for fam, cap in max_allowed.items():
        base_py = _OPS_DIR / fam / "base.py"
        tree = ast.parse(base_py.read_text(encoding="utf-8"), filename=str(base_py))
        raises = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Raise)
            and (
                (isinstance(node.exc, ast.Name) and node.exc.id == "NotImplementedError")
                or (
                    isinstance(node.exc, ast.Call)
                    and isinstance(node.exc.func, ast.Name)
                    and node.exc.func.id == "NotImplementedError"
                )
            )
        ]
        total += len(raises)
        assert len(raises) <= cap, f"_ops/{fam}/base.py has {len(raises)} NotImplementedError raises (cap {cap}): lines {raises}"

        # Specifically ensure class MoEBase itself has ZERO raise NotImplementedError
        if fam == "moe":
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == "MoEBase":
                    cls_raises = [
                        sub.lineno
                        for sub in ast.walk(node)
                        if isinstance(sub, ast.Raise)
                        and isinstance(sub.exc, (ast.Name, ast.Call))
                        and (
                            (isinstance(sub.exc, ast.Name) and sub.exc.id == "NotImplementedError")
                            or (
                                isinstance(sub.exc, ast.Call)
                                and isinstance(sub.exc.func, ast.Name)
                                and sub.exc.func.id == "NotImplementedError"
                            )
                        )
                    ]
                    assert not cls_raises, f"class MoEBase still raises NotImplementedError at lines {cls_raises}"
    assert total <= 10, f"Total NotImplementedError raises across all base.py files is {total} (cap 10, was 51)"


def test_comm_base_uses_strongly_typed_launch_args_no_star_args() -> None:
    """Verify CommBase._launch_* methods take strongly-typed Comm*Args structs (zero *args)."""
    comm_base_py = _OPS_DIR / "comm" / "base.py"
    tree = ast.parse(comm_base_py.read_text(encoding="utf-8"), filename=str(comm_base_py))
    launch_methods: list[ast.FunctionDef] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "CommBase":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("_launch_"):
                    launch_methods.append(item)
    assert len(launch_methods) == 5
    for fn in launch_methods:
        assert fn.args.vararg is None, f"CommBase.{fn.name} still uses *args"
        assert fn.args.kwarg is None, f"CommBase.{fn.name} uses **kwargs"
        assert len(fn.args.args) == 2, f"CommBase.{fn.name} should take (self, args), got {[a.arg for a in fn.args.args]}"
        assert fn.args.args[1].arg == "args"
        dec_names = [d.id for d in fn.decorator_list if isinstance(d, ast.Name)]
        assert "abstractmethod" in dec_names, f"CommBase.{fn.name} must be @abstractmethod"


def test_capability_protocol_matrix_matches_hardware_support() -> None:
    """Verify each arch subclass satisfies ONLY the capability protocols it genuinely supports."""
    ctx9 = DeviceContext(0, 9, 0, 132, 232448, "H200")
    ctx10 = DeviceContext(0, 10, 3, 148, 232448, "B300")
    ctx12 = DeviceContext(0, 12, 0, 170, 101376, "RTX 5090")

    # MoE capability matrix
    m9, m10, m12 = MoESM90(ctx9), MoESM100(ctx10), MoESM120(ctx12)
    assert isinstance(m9, SortedRouting)
    assert not isinstance(m9, CompactRouting)
    assert not isinstance(m9, SlotRouting)
    assert not isinstance(m9, SharedExpertCapable)
    assert not isinstance(m9, FusedCombine)

    assert isinstance(m10, CompactRouting)
    assert isinstance(m10, SlotRouting)
    assert isinstance(m10, SharedExpert) and isinstance(m10, SharedExpertCapable) and m10.supports_shared_expert
    assert not isinstance(m10, SortedRouting)
    assert not isinstance(m10, FusedCombine)

    assert isinstance(m12, CompactRouting)
    assert isinstance(m12, FusedCombine)
    assert not isinstance(m12, SortedRouting)
    assert not isinstance(m12, SlotRouting)
    assert not isinstance(m12, SharedExpertCapable)

    # Dense capability matrix
    d9, d10, d12 = DenseSM90(ctx9), DenseSM100(ctx10), DenseSM120(ctx12)
    for d in (d9, d10, d12):
        assert isinstance(d, DensePlannable)
    assert not isinstance(d9, DenseMXFP8Capable) and isinstance(d9, DenseQXCapable)
    assert isinstance(d10, DenseMXFP8Capable) and not isinstance(d10, DenseQXCapable)
    assert not isinstance(d10, DenseBF16XCapable) and not isinstance(d10, DenseRMSNormCapable)
    assert isinstance(d12, DenseMXFP8Capable) and isinstance(d12, DenseQXCapable)
    assert isinstance(d12, DenseBF16XCapable) and isinstance(d12, DenseRMSNormCapable)

    # Quant capability matrix
    q9, q10, q12 = QuantSM90(ctx9), QuantSM100(ctx10), QuantSM120(ctx12)
    assert isinstance(q9, HopperQuantCapable) and not isinstance(q9, MXFP8QuantCapable)
    assert isinstance(q10, MXFP8QuantCapable) and not isinstance(q10, HopperQuantCapable)
    assert isinstance(q12, MXFP8QuantCapable) and not isinstance(q12, HopperQuantCapable)

    # Attention, Comm, GDN capability checks
    assert isinstance(PrefillSM120(ctx12), PrefillCapable)
    assert isinstance(PagedPrefillSM120(ctx12), PagedPrefillCapable)
    assert isinstance(DecodeSM120(ctx12), PagedDecodeCapable)
    assert not isinstance(DecodeSM90(ctx9), PagedDecodeCapable)
    assert not isinstance(DecodeSM100(ctx10), PagedDecodeCapable)

    c12 = CommSM120(ctx12)
    assert isinstance(c12, P2PAllReduceCapable)
    assert isinstance(c12, P2PMoeCombineCapable)
    assert isinstance(c12, P2PRMSNormCapable)

    g10 = GdnSM100(ctx10)
    assert isinstance(g10, GdnDecodeCapable)
    assert isinstance(g10, GdnConv1DCapable)
    assert inspect.signature(g10.__init__)  # accepts DeviceContext
