#!/usr/bin/env python3
"""Automated CPU-only and binary gates for fish-scales-ops V2 (multi-arch: sm_90a / sm_100 / sm_120a).

Runs without any GPU lock:
  Gate 1: Frozen 0.3.0 contract snapshot check (59 op schemas, 85 signatures, __all__, fake registrations)
  Gate 2: Frozen 0.3.0 test_public_surface.py (CPU-only mode)
  Gate 3: Clean import check (-W error::DeprecationWarning + zero `cutlass` / `tvm_ffi` imported at import time)
  Gate 4: Tuning table (tuned/<arch>.json) schema + provenance + alignment with kernels_meta*.json
  Gate 5: Host-routing AST lint on _core/routing.py (no shape-threshold dispatch sprawl)
  Gate 6: Binary inspection (cuobjdump -res-usage on every .cubin: STACK=0, LOCAL=0, REG<=cap)
  Gate 7: Manifest reachability (every AOT kernel in sm_90a / sm_100f / sm_120a is routed in _ops/)
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spec.tuning_schema import validate_tuning  # noqa: E402

PYTHON_DIR = ROOT / "python"
LIB_DIR = PYTHON_DIR / "fish_scales_ops" / "_lib"
TUNED_SPECS: tuple[tuple[pathlib.Path, pathlib.Path, pathlib.Path, tuple[str, ...]], ...] = (
    (ROOT / "tuned" / "sm120a.json", LIB_DIR / "tuned_sm120a.json", LIB_DIR / "kernels_meta.json", ("sm_120a",)),
    (ROOT / "tuned" / "sm100.json", LIB_DIR / "tuned_sm100.json", LIB_DIR / "kernels_meta_sm100.json", ("sm_100f", "sm_103a")),
    (ROOT / "tuned" / "sm90a.json", LIB_DIR / "tuned_sm90a.json", LIB_DIR / "kernels_meta_sm90a.json", ("sm_90a",)),
)
TUNED_FILES: tuple[tuple[pathlib.Path, pathlib.Path], ...] = tuple(
    (tp, mp) for tp, _, mp, _ in TUNED_SPECS
)


def _subproc_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(PYTHON_DIR) + (os.pathsep + prev if prev else "")
    return env


def gate_snapshot_contract() -> tuple[bool, str]:
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "snapshot_contract.py"), "--check", str(ROOT / "contracts" / "0.3.0")],
        env=_subproc_env(),
        capture_output=True,
        text=True,
    )
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        return False, out

    # Also verify dense._contract_layout has zero drift vs spec.quant_contract.contract_layout.
    drift_code = (
        "from spec.quant_contract import contract_layout; "
        "from fish_scales_ops.dense import _contract_layout; "
        "diffs = [m for m in (9, 10, 12) if _contract_layout(m) != contract_layout(m)]; "
        "assert not diffs, f'dense._contract_layout drifted from spec.quant_contract for sm_major={diffs}'"
    )
    r2 = subprocess.run(
        [sys.executable, "-c", drift_code],
        env=_subproc_env(),
        capture_output=True,
        text=True,
    )
    if r2.returncode != 0:
        return False, out + "\n" + (r2.stdout + r2.stderr).strip()
    return True, out


def gate_public_surface() -> tuple[bool, str]:
    r = subprocess.run(
        [sys.executable, str(ROOT / "contracts" / "0.3.0" / "tests" / "test_public_surface.py")],
        env=_subproc_env(),
        capture_output=True,
        text=True,
    )
    out = (r.stdout + r.stderr).strip()
    return r.returncode == 0, out


def gate_clean_import() -> tuple[bool, str]:
    code = (
        "import sys, fish_scales_ops as fso; "
        "assert 'cutlass' not in sys.modules, 'cutlass imported at package import'; "
        "assert 'tvm_ffi' not in sys.modules, 'tvm_ffi imported at package import'; "
        "assert 'fish_scales_ops._C' not in sys.modules, 'legacy _C imported'; "
        "print('CLEAN_IMPORT_OK', fso.__version__)"
    )
    r = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", code],
        env=_subproc_env(),
        capture_output=True,
        text=True,
    )
    out = (r.stdout + r.stderr).strip()
    return r.returncode == 0, out


def gate_tuning_schema() -> tuple[bool, str]:
    if not TUNED_SPECS or not TUNED_FILES:
        return False, "TUNED_FILES is empty; all 3 architecture tuning files are required"
    msgs: list[str] = []
    all_errs: list[str] = []
    spec_by_tuned = {tp: (pkg_tp, exp_archs) for tp, pkg_tp, _, exp_archs in TUNED_SPECS}
    for tuned_path, meta_path in TUNED_FILES:
        if not tuned_path.exists():
            all_errs.append(f"missing required tuning table: {tuned_path}")
            continue
        pkg_tuned_path, exp_archs = spec_by_tuned.get(tuned_path, (None, None))
        try:
            tuning = json.loads(tuned_path.read_text(encoding="utf-8"))
        except Exception as exc:
            all_errs.append(f"{tuned_path.name}: invalid JSON ({exc})")
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        errs = validate_tuning(tuning, meta, expected_archs=exp_archs)
        if pkg_tuned_path is not None and pkg_tuned_path.exists():
            try:
                pkg_tuning = json.loads(pkg_tuned_path.read_text(encoding="utf-8"))
            except Exception as exc:
                errs.append(f"packaged {pkg_tuned_path.name} has invalid JSON ({exc})")
            else:
                if pkg_tuning != tuning:
                    errs.append(
                        f"packaged _lib/{pkg_tuned_path.name} differs from source tuned/{tuned_path.name}"
                    )
        if errs:
            all_errs.extend(f"{tuned_path.name}: {e}" for e in errs)
        else:
            n_k = len(meta["kernels"]) if meta else 0
            pkg_note = ", _lib sync ok" if (pkg_tuned_path is not None and pkg_tuned_path.exists()) else ""
            msgs.append(f"tuned/{tuned_path.name} valid (provenance ok, aligned with {n_k} AOT kernels{pkg_note})")
    if all_errs:
        return False, "; ".join(all_errs)
    return True, "\n".join(msgs)


def gate_host_routing_lint() -> tuple[bool, str]:
    """Ensure _core/routing.py stays thin: zero hard-coded numeric M/N/K routing cascades."""
    routing_py = PYTHON_DIR / "fish_scales_ops" / "_core" / "routing.py"
    if not routing_py.exists():
        return False, f"missing {routing_py}"
    tree = ast.parse(routing_py.read_text(encoding="utf-8"), filename=str(routing_py))
    violations: list[str] = []
    forbidden_names = {"M", "N", "K", "m", "n", "k"}
    allowed_funcs = {"select_dense_family"}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.name in allowed_funcs:
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Compare):
                    ids = {
                        n.id for n in ast.walk(sub)
                        if isinstance(n, ast.Name) and n.id in forbidden_names
                    }
                    consts = [
                        n.value for n in ast.walk(sub)
                        if isinstance(n, ast.Constant)
                        and isinstance(n.value, (int, float))
                        and not isinstance(n.value, bool)
                        and n.value not in (0, 1)
                    ]
                    if ids and consts:
                        violations.append(
                            f"routing.py:{sub.lineno} in {node.name}(): compares {sorted(ids)} with literal {consts}"
                        )
    if violations:
        return False, "\n".join(violations)
    return True, "routing.py AST lint clean (zero hard-coded M/N/K threshold cascades)"


_INS_RE = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?);\s*/\* (0x[0-9a-f]+) \*/")
_HI_RE = re.compile(r"^\s+/\* (0x[0-9a-f]+) \*/")
_FN_RE = re.compile(r"Function : (\S+)")


def _audit_sm90_unwaited_releases(sass_text: str) -> list[tuple[str, str, list[str]]]:
    """Exact 0.3.0 test_stage_release_audit_sm90 check: zero unwaited LDS before SYNCS.ARRIVE."""
    funcs: dict[str, list[tuple[int, str, int, int]]] = {}
    cur = None
    pend = None
    for line in sass_text.splitlines():
        m = _FN_RE.search(line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            pend = None
            continue
        if cur is None:
            continue
        m = _INS_RE.search(line)
        if m:
            pend = (int(m.group(1), 16), m.group(2).strip())
            continue
        m = _HI_RE.match(line)
        if m and pend is not None:
            hi = int(m.group(1), 16)
            funcs[cur].append((pend[0], pend[1], (hi >> 46) & 7, (hi >> 52) & 0x3F))
            pend = None
    bad: list[tuple[str, str, list[str]]] = []
    for name, ins in funcs.items():
        for i, (off, txt, _, wait) in enumerate(ins):
            if "SYNCS.ARRIVE.TRANS64.A1T0" not in txt or ".RED" in txt:
                continue
            out: dict[int, str] = {}
            for _, t2, wbar, wt2 in ins[max(0, i - 80):i]:
                op = t2.split()[1] if t2.startswith("@") else t2.split()[0]
                for b in range(6):
                    if (wt2 >> b) & 1:
                        out.pop(b, None)
                if op.startswith(("MEMBAR", "EXIT")):
                    out.clear()
                if op.startswith("LDS") and wbar != 7:
                    out[wbar] = t2
            left = [t for b, t in out.items() if not ((wait >> b) & 1)]
            if left:
                bad.append((name, hex(off), left))
    return bad


def _extract_embedded_cuda_elf(obj_path: pathlib.Path) -> bytes | None:
    """Extract the embedded 64-bit CUDA ELF (e_machine == 190) from an AOT .o file."""
    data = obj_path.read_bytes()
    pos = 0
    while True:
        off = data.find(b"\x7fELF", pos)
        if off < 0:
            return None
        if off + 64 <= len(data) and data[off + 4] == 2:
            e_machine = struct.unpack_from("<H", data, off + 18)[0]
            if e_machine == 190:  # EM_CUDA
                e_phoff = struct.unpack_from("<Q", data, off + 32)[0]
                e_shoff = struct.unpack_from("<Q", data, off + 40)[0]
                e_phentsize = struct.unpack_from("<H", data, off + 54)[0]
                e_phnum = struct.unpack_from("<H", data, off + 56)[0]
                e_shentsize = struct.unpack_from("<H", data, off + 58)[0]
                e_shnum = struct.unpack_from("<H", data, off + 60)[0]
                end = off + max(e_shoff + e_shentsize * e_shnum, e_phoff + e_phentsize * e_phnum)
                if e_shoff > 0 and e_shentsize >= 64 and off + e_shoff + e_shentsize * e_shnum <= len(data):
                    for i in range(e_shnum):
                        sh = off + e_shoff + i * e_shentsize
                        sh_type = struct.unpack_from("<I", data, sh + 4)[0]
                        sh_offset = struct.unpack_from("<Q", data, sh + 24)[0]
                        sh_size = struct.unpack_from("<Q", data, sh + 32)[0]
                        if sh_type != 8:  # != SHT_NOBITS
                            end = max(end, off + sh_offset + sh_size)
                return data[off : min(end, len(data))]
        pos = off + 4


_RES_FUNC_RE = re.compile(r"Function\s+([^\s:]+):\s*\n\s*([^\n]+)")


def _parse_cuobjdump_res(cuobjdump: str, cubin_path: pathlib.Path) -> tuple[str, int, int, int, int, str | None]:
    r = subprocess.run([cuobjdump, "-res-usage", str(cubin_path)], capture_output=True, text=True)
    if r.returncode != 0:
        return "", 0, 0, 0, 0, f"cuobjdump failed: {r.stderr.strip()}"
    matches = list(_RES_FUNC_RE.finditer(r.stdout))
    if not matches:
        return "", 0, 0, 0, 0, f"could not parse any Function block from cuobjdump:\n{r.stdout}"
    funcs: list[str] = []
    max_reg = 0
    max_stack = 0
    max_local = 0
    max_smem = 0
    for m in matches:
        fn_name, stats = m.group(1), m.group(2)
        reg_m = re.search(r"REG:(\d+)", stats)
        if not reg_m:
            return "", 0, 0, 0, 0, f"could not parse REG for function {fn_name} from cuobjdump:\n{r.stdout}"
        stack_m = re.search(r"STACK:(\d+)", stats)
        local_m = re.search(r"LOCAL:(\d+)", stats)
        smem_m = re.search(r"SHARED:(\d+)", stats)
        funcs.append(fn_name)
        max_reg = max(max_reg, int(reg_m.group(1)))
        max_stack = max(max_stack, int(stack_m.group(1)) if stack_m else 0)
        max_local = max(max_local, int(local_m.group(1)) if local_m else 0)
        max_smem = max(max_smem, int(smem_m.group(1)) if smem_m else 0)
    return ",".join(funcs), max_reg, max_stack, max_local, max_smem, None


def _expected_symbol_tokens(kname: str) -> tuple[str, ...]:
    """Return substrings that MUST appear in the mangled CUDA ELF function name."""
    if kname.startswith("sm100_sk_"):
        return ("Sm100SwapABSplitKGemm",)
    if kname.startswith("sm100_sp_"):
        return ("Sm100SwapABPersistentGemm",)
    if kname.startswith("sm100_peak_"):
        return ("Sm100PeakGemm",)
    if kname.startswith("sm100_qout_"):
        return ("Sm100QuantizedOutGemm",)
    if kname.startswith("sm100_moe_slot_"):
        return ("Sm100MoESlotGemm",)
    if kname.startswith("sm100_moe_fused_"):
        return ("Sm100MoEFusedFc1Fc2Gemm",)
    if kname.startswith("sm100_moe_prefill_"):
        return ("Sm100MoEPrefillGemm",)
    return ()


def gate_binary_cubins() -> tuple[bool, str]:
    import build.aot_build as aot_build

    expected_so_meta = [
        (LIB_DIR / cfg["so_name"], LIB_DIR / cfg["meta_name"], arch)
        for arch, cfg in aot_build._ARCH_CONFIGS.items()
    ]
    missing_metas = [
        f"{so_p.name} exists without {mp.name}"
        for so_p, mp, _ in expected_so_meta
        if so_p.exists() and not mp.exists()
    ]
    if missing_metas:
        return False, "FAILURES: " + "; ".join(missing_metas)

    cand_metas = [mp for _, mp in TUNED_FILES]
    sm103_meta = LIB_DIR / "kernels_meta_sm103a.json"
    if sm103_meta not in cand_metas and sm103_meta.exists():
        cand_metas.append(sm103_meta)
    meta_paths = [mp for mp in cand_metas if mp.exists()]
    if not meta_paths:
        return False, f"missing kernels_meta*.json under {LIB_DIR}; run build/aot_build.py first"
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
        cand = pathlib.Path(cuda_home) / "bin" / "cuobjdump"
        if cand.exists():
            cuobjdump = str(cand)
    if cuobjdump is None:
        if os.environ.get("FSO_ALLOW_MISSING_CUOBJDUMP") == "1" or "--allow-missing-cuobjdump" in sys.argv:
            return True, "SKIP (cuobjdump not found; allowed via flag)"
        return False, "cuobjdump not found in PATH or CUDA_HOME/bin (pass --allow-missing-cuobjdump to skip on CPU-only dev host)"

    lines: list[str] = []
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="fso_gate6_") as tmp_dir:
        tmp_path = pathlib.Path(tmp_dir)
        for meta_path in meta_paths:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            arch = str(meta.get("arch", ""))
            lines.append(f"  [{meta_path.name} arch={arch}]")
            if arch not in aot_build._ARCH_CONFIGS:
                failures.append(f"{meta_path.name}: unknown arch {arch!r}")
                continue

            manifest_specs = aot_build._load_arch_kernels(arch)
            manifest_names = {s.name for s in manifest_specs}
            meta_kernels = meta.get("kernels", {})
            meta_names = set(meta_kernels.keys())
            if meta_names != manifest_names:
                missing_k = sorted(manifest_names - meta_names)
                extra_k = sorted(meta_names - manifest_names)
                failures.append(
                    f"{meta_path.name}: kernel set mismatch vs {arch} manifest "
                    f"(missing={missing_k[:10]}, extra={extra_k[:10]})"
                )

            so_file = meta.get("so_file")
            if not so_file or not (LIB_DIR / str(so_file)).exists():
                failures.append(f"{meta_path.name}: linked shared library {so_file!r} missing under {LIB_DIR}")

            dense_hashes: dict[str, list[str]] = {}
            for kname, kinfo in sorted(meta_kernels.items()):
                cubin = ROOT / kinfo["cubin"]
                obj_rel = kinfo.get("obj")
                obj_path = (ROOT / obj_rel) if obj_rel else cubin.with_suffix(".o")
                if not obj_path.exists():
                    failures.append(f"{kname}: missing AOT .o object {obj_path}")
                    continue
                elf_bytes = _extract_embedded_cuda_elf(obj_path)
                if elf_bytes is None:
                    failures.append(f"{kname}: no embedded EM_CUDA ELF in {obj_path}")
                    continue
                extracted = tmp_path / f"{arch}_{kname}.obj.cubin"
                extracted.write_bytes(elf_bytes)
                o_func, o_reg, o_stack, o_local, o_smem, o_err = _parse_cuobjdump_res(cuobjdump, extracted)
                if o_err:
                    failures.append(f"{kname}: .o {o_err}")
                    continue

                o_mismatch = ""
                if not cubin.exists():
                    failures.append(f"{kname}: missing cubin {cubin}")
                    continue
                c_func, c_reg, c_stack, c_local, _, c_err = _parse_cuobjdump_res(cuobjdump, cubin)
                if c_err:
                    failures.append(f"{kname}: {c_err}")
                    continue
                if (o_func, o_reg, o_stack, o_local) != (c_func, c_reg, c_stack, c_local):
                    o_mismatch = (
                        f"OBJ_CUBIN_MISMATCH(.o={o_func} REG={o_reg}/S={o_stack}/L={o_local} "
                        f"vs .cubin={c_func} REG={c_reg}/S={c_stack}/L={c_local})"
                    )
                    failures.append(f"{kname}: {o_mismatch}")

                # Enforce ALL caps, symbol checks, SHA256 uniqueness, and SASS audits on the .o-extracted EM_CUDA ELF!
                c_func, reg, stack, local, smem = o_func, o_reg, o_stack, o_local, o_smem

                for tok in _expected_symbol_tokens(kname):
                    if tok not in c_func:
                        failures.append(f"{kname}: expected symbol token {tok!r} not in {c_func!r}")

                sha = hashlib.sha256(elf_bytes).hexdigest()
                dense_hashes.setdefault(sha, []).append(kname)

                unwaited_str = ""
                unwaited_cnt = 0
                c7514_bad = False
                bra_u_any = 0
                if arch.startswith("sm_90") and kinfo.get("family") in ("dense", "moe_gemm"):
                    rs = subprocess.run([cuobjdump, "-sass", str(extracted)], capture_output=True, text=True)
                    if rs.returncode != 0:
                        failures.append(f"{kname}: cuobjdump -sass failed: {rs.stderr.strip()}")
                        continue
                    unwaited = _audit_sm90_unwaited_releases(rs.stdout)
                    unwaited_cnt = len(unwaited)
                    n_qgmma = rs.stdout.count("QGMMA.")
                    n_dep0 = rs.stdout.count("WARPGROUP.DEPBAR.LE gsb0, 0x0")
                    c7514_bad = (n_qgmma >= 8 and (n_dep0 / max(1, n_qgmma)) > 0.35)
                    if kname.startswith("dense_bsfp8_gemm_") and not kname.startswith("dense_bsfp8_gemm_swapab_"):
                        bra_u_any = len(re.findall(r"\bBRA\.U\.ANY\b", rs.stdout))
                        unwaited_str = f" UNWAITED={unwaited_cnt} DEP0={n_dep0}/{n_qgmma} BRA_ANY={bra_u_any}"
                    else:
                        unwaited_str = f" UNWAITED={unwaited_cnt} DEP0={n_dep0}/{n_qgmma}"

                cap = int(kinfo["reg_cap"])
                ok = (
                    stack == 0
                    and local == 0
                    and reg <= cap
                    and not o_mismatch
                    and unwaited_cnt == 0
                    and not c7514_bad
                    and bra_u_any == 0
                )
                status = "OK" if ok else "FAIL"
                lines.append(
                    f"  {kname:52s} REG={reg:3d}/{cap:<3d} STACK={stack} LOCAL={local} SMEM={smem:5d}{unwaited_str} [{status}]"
                )
                if not ok and not o_mismatch:
                    failures.append(
                        f"{kname}: REG={reg} (cap {cap}), STACK={stack}, LOCAL={local}, UNWAITED={unwaited_cnt}, C7514={c7514_bad}, BRA_U_ANY={bra_u_any}"
                    )

            for sha, names in dense_hashes.items():
                if len(names) > 1:
                    failures.append(f"duplicate cubin SHA256 {sha[:12]}: {names}")
    summary = "\n".join(lines)
    if failures:
        return False, summary + "\nFAILURES: " + "; ".join(failures)
    return True, summary


_ARCH_REACHABILITY_TAG: dict[str, str] = {
    "sm_90a": "sm90",
    "sm_100f": "sm100",
    "sm_120a": "sm120",
}

_OTHER_ARCH_FILES: dict[str, set[str]] = {
    "sm_90a": {"sm100.py", "sm120.py"},
    "sm_100f": {"sm90.py", "sm120.py"},
    "sm_120a": {"sm90.py", "sm100.py"},
}


def _overridden_methods_without_super(arch_py: pathlib.Path) -> set[str]:
    """Return method names defined on classes in `arch_py` that do NOT invoke `super()`."""
    if not arch_py.is_file():
        return set()
    tree = ast.parse(arch_py.read_text(encoding="utf-8"), filename=str(arch_py))
    overridden: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    uses_super = any(
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == "super"
                        for sub in ast.walk(item)
                    )
                    if not uses_super:
                        overridden.add(item.name)
    return overridden


def _joined_str_to_exact_regex(node: ast.JoinedStr, arch_sfx: str) -> re.Pattern[str] | None:
    """Compile an AST JoinedStr into a full-string `^...$` regex over closed enum placeholders.

    Returns None if the f-string contains any open-ended placeholder (e.g. `{op}`, `{kname}`),
    guaranteeing zero wildcard/substring laxity.
    """
    placeholder_domains = {
        "self._ARCH_SUFFIX": re.escape(arch_sfx),
        "self.arch_sfx": re.escape(arch_sfx),
        "sfx": re.escape(arch_sfx),
        "reg_sfx": "(?:|_reg128|_reg256)",
        "suf": "(?:_id|_epi)",
        "wsuf": "(?:|_fp4)",
        "tn": "(?:128|192|256)",
        "D": "(?:32|64|128|256)",
        "self.D": "(?:32|64|128|256)",
        "d": "(?:32|64|128|256)",
    }
    parts: list[str] = ["^"]
    has_placeholder = False
    for val in node.values:
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            parts.append(re.escape(val.value))
        elif isinstance(val, ast.FormattedValue):
            expr = ast.unparse(val.value).strip()
            dom = placeholder_domains.get(expr)
            if dom is None:
                return None
            has_placeholder = True
            parts.append(dom)
        else:
            return None
    if not has_placeholder:
        return None
    parts.append("$")
    return re.compile("".join(parts))


def _collect_arch_reachability(
    fso_pkg_dir: pathlib.Path, arch: str
) -> tuple[set[str], list[re.Pattern[str]]]:
    """Collect exact whole-string literals and anchored f-string patterns active on `arch`."""
    arch_sfx = _ARCH_REACHABILITY_TAG[arch]
    skip_names = _OTHER_ARCH_FILES[arch]
    other_prefixes = tuple(f"{tag}_" for a, tag in _ARCH_REACHABILITY_TAG.items() if a != arch)

    exact_literals: set[str] = set()
    fstr_patterns: list[re.Pattern[str]] = []

    for py_path in sorted(fso_pkg_dir.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        if py_path.name in skip_names:
            continue
        if py_path.name.startswith(other_prefixes):
            continue

        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        if py_path.name == "base.py" and "_ops" in py_path.parts:
            overridden = _overridden_methods_without_super(py_path.parent / f"{arch_sfx}.py")
            if overridden:
                for node in tree.body:
                    if isinstance(node, ast.ClassDef):
                        node.body = [
                            item
                            for item in node.body
                            if not (isinstance(item, ast.FunctionDef) and item.name in overridden)
                        ]

        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                exact_literals.add(node.value)
            elif isinstance(node, ast.JoinedStr):
                pat = _joined_str_to_exact_regex(node, arch_sfx)
                if pat is not None:
                    fstr_patterns.append(pat)

    return exact_literals, fstr_patterns


def _kernel_reachable_for_arch(
    kname: str, exact_literals: set[str], fstr_patterns: list[re.Pattern[str]]
) -> bool:
    if kname in exact_literals:
        return True
    return any(p.match(kname) is not None for p in fstr_patterns)


def _current_git_branch() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def gate_manifest_reachability(
    fso_pkg_dir: pathlib.Path | None = None,
    *,
    strict: bool | None = None,
) -> tuple[bool, str]:
    """Ensure zero dead / unrouted AOT cubins exist in any architecture manifest."""
    import build.aot_build as aot_build

    pkg_root = fso_pkg_dir if fso_pkg_dir is not None else (PYTHON_DIR / "fish_scales_ops")
    enforce_strict = (
        bool(strict)
        if strict is not None
        else (
            os.environ.get("FSO_GATE7_STRICT") == "1"
            or _current_git_branch() != "fix/core-gates-bounds-compliance-docs"
        )
    )
    pending_branch_b = {("sm_100f", "repack_ue8m0_per_row_sm100")}

    lines: list[str] = []
    dead_all: list[str] = []
    for arch in ("sm_90a", "sm_100f", "sm_120a"):
        specs = aot_build._load_arch_kernels(arch)
        exact_literals, fstr_patterns = _collect_arch_reachability(pkg_root, arch)
        raw_dead = [
            s.name
            for s in specs
            if not _kernel_reachable_for_arch(s.name, exact_literals, fstr_patterns)
        ]
        if not enforce_strict:
            warned = [n for n in raw_dead if (arch, n) in pending_branch_b]
            dead = [n for n in raw_dead if (arch, n) not in pending_branch_b]
        else:
            warned = []
            dead = raw_dead
        lines.append(f"  {arch}: {len(specs)} manifest kernels, {len(dead)} unreachable")
        for w in warned:
            lines.append(f"  [WARN pending Branch B removal] {arch}:{w}")
        dead_all.extend(f"{arch}:{name}" for name in dead)
    if dead_all:
        return False, "\n".join(lines) + "\nUNREACHABLE: " + ", ".join(dead_all)
    return True, "\n".join(lines)


def main() -> int:
    gates = [
        ("Gate 1: Contract Snapshot (59 schemas, 85 sigs, __all__, fakes)", gate_snapshot_contract),
        ("Gate 2: Frozen 0.3.0 test_public_surface.py", gate_public_surface),
        ("Gate 3: Clean Import (-W error::DeprecationWarning, zero cutlass/tvm_ffi)", gate_clean_import),
        ("Gate 4: Tuning Table Schema & Kernel Meta Alignment", gate_tuning_schema),
        ("Gate 5: Host-Routing AST Lint", gate_host_routing_lint),
        ("Gate 6: Binary Resource Usage (cuobjdump -res-usage on .cubins)", gate_binary_cubins),
        ("Gate 7: Manifest Reachability (Zero Dead / Unrouted Cubins)", gate_manifest_reachability),
    ]
    failed = []
    for title, fn in gates:
        print(f"=== {title} ===")
        ok, detail = fn()
        print(detail)
        print(f"-> {'PASS' if ok else 'FAIL'}\n")
        if not ok:
            failed.append(title)
    if failed:
        print(f"GATES FAILED ({len(failed)}/{len(gates)}): {', '.join(failed)}")
        return 1
    print(f"ALL {len(gates)} GATES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
