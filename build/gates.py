#!/usr/bin/env python3
"""Automated CPU-only and binary gates for fish-scales-ops V2 (multi-arch: sm_90a / sm_100 / sm_120a).

Runs without any GPU lock:
  Gate 1: Frozen 0.3.0 contract snapshot check (59 op schemas, 85 signatures, __all__, fake registrations)
  Gate 2: Frozen 0.3.0 test_public_surface.py (CPU-only mode)
  Gate 3: Clean import check (-W error::DeprecationWarning + zero `cutlass` / `tvm_ffi` imported at import time)
  Gate 4: Tuning table (tuned/<arch>.json) schema + provenance + alignment with kernels_meta*.json
  Gate 5: Host-routing AST lint on _core/routing.py (no shape-threshold dispatch sprawl)
  Gate 6: Binary inspection (cuobjdump -res-usage on every .cubin: STACK=0, LOCAL=0, REG<=cap)
  Gate 7: 3-Layer Manifest Reachability (L1 static AST + L2 dynamic dispatch sweeps +
          L3 explicit justification/completeness check — zero dead or shadowed cubins)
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
            if ("SYNCS.ARRIVE.TRANS64.A1T0" not in txt and "SYNCS.ARRIVE.TRANS64.ART0" not in txt) or ".RED" in txt:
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
            else:
                seal_ok, seal_msg = aot_build.verify_bundle_seal(LIB_DIR, arch, meta_path=meta_path)
                if not seal_ok:
                    failures.append(f"{meta_path.name}: {seal_msg}")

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
        "decode_tile": "(?:8|16|32|64)",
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


_GATE7_ALLOWED_CATEGORIES: frozenset[str] = frozenset(
    (
        "direct_1to1_op",
        "alignment_or_dtype_fallback",
        "moe_glue_or_grouped_variant",
        "env_or_tuning_override",
    )
)

# Layer 3 explicit categorization for non-auto-swept kernels (direct 1:1 ops, alignment/dtype
# fallbacks, MoE glue kernels, and explicit env-override routes).
# Production dense dispatch kernels on sm_90a / sm_100f MUST be proven by Layer 2 dynamic sweeps
# and are forbidden from appearing here.
_GATE7_LAYER3_JUSTIFICATIONS: dict[str, dict[str, tuple[str, str]]] = {
    "sm_90a": {
        # Quantization (13): direct 1:1 / alignment / late-store / sorted-gather ops
        "rmsnorm_quantize_1x128_sm90": ("direct_1to1_op", "Producer-fused SM90 RMSNorm + 1x128 contract activation quantizer"),
        "quantize_1x128_lanes_sm90": ("direct_1to1_op", "Primary SM90 1x128 activation quantizer"),
        "quantize_1x128_lanes_late_sm90": ("alignment_or_dtype_fallback", "Late-store 1x128 variant for large K/M"),
        "quantize_1x128_fallback_sm90": ("alignment_or_dtype_fallback", "Fallback 1x128 quantizer for unaligned/tail K"),
        "quantize_1x128_fallback_lanes_sm90": ("alignment_or_dtype_fallback", "Lane-vectorized fallback for partial K"),
        "quantize_128x128_sm90": ("direct_1to1_op", "SM90 128x128 block-FP8 weight quantizer"),
        "quantize_1x128_grouped_gather_sm90": ("direct_1to1_op", "MoE grouped gather + 1x128 quantizer"),
        "silu_chunk_mul_quantize_1x128_grouped_sm90": ("direct_1to1_op", "MoE grouped SwiGLU + 1x128 quantizer"),
        "quantize_1x128_sorted_gather_pair_sm90": ("moe_glue_or_grouped_variant", "Sorted MoE pair-gather 1x128 quantizer"),
        "quantize_1x128_sorted_gather_token_sm90": ("moe_glue_or_grouped_variant", "Sorted MoE token-gather 1x128 quantizer"),
        "quantize_1x128_sorted_gather_token_late_sm90": ("moe_glue_or_grouped_variant", "Sorted MoE late-store token-gather quantizer"),
        "silu_chunk_mul_quantize_1x128_sorted_sm90": ("direct_1to1_op", "Sorted MoE SwiGLU + 1x128 quantizer"),
        "silu_mul_quantize_1x128_sm90": ("direct_1to1_op", "Dense SwiGLU pair-output 1x128 quantizer"),
        # MoE glue (11): dtype/reg-bucket router, routing builder, sorted builder, combine
        "moe_topk_from_logits_u16_sm90": ("alignment_or_dtype_fallback", "BF16/FP16 top-k router (E > 256)"),
        "moe_topk_from_logits_f32_sm90": ("alignment_or_dtype_fallback", "FP32 top-k router (E > 256)"),
        "moe_topk_from_logits_u16_reg128_sm90": ("moe_glue_or_grouped_variant", "BF16/FP16 register top-k router (E <= 128)"),
        "moe_topk_from_logits_f32_reg128_sm90": ("moe_glue_or_grouped_variant", "FP32 register top-k router (E <= 128)"),
        "moe_topk_from_logits_u16_reg256_sm90": ("moe_glue_or_grouped_variant", "BF16/FP16 register top-k router (128 < E <= 256)"),
        "moe_topk_from_logits_f32_reg256_sm90": ("moe_glue_or_grouped_variant", "FP32 register top-k router (128 < E <= 256)"),
        "moe_build_routing_sm90": ("direct_1to1_op", "Single-CTA MoE routing histogram/prefix builder"),
        "moe_build_routing_multi_sm90": ("moe_glue_or_grouped_variant", "Multi-CTA MoE routing builder for large M*topk"),
        "moe_build_sorted_sm90": ("direct_1to1_op", "Sorted MoE token permutation builder"),
        "moe_build_sorted_private_sm90": ("moe_glue_or_grouped_variant", "Private-histogram sorted builder for small E"),
        "moe_combine_sm90": ("direct_1to1_op", "SM90 MoE weighted scatter-add combine"),
    },
    "sm_100f": {
        # Quantization (16): direct 1:1 / wide-vs-narrow pointer-alignment / shared-expert gather
        "quantize_1x32_fp32_sm100": ("direct_1to1_op", "SM100 1x32 FP32-scale activation quantizer"),
        "quantize_1x32_packed_wide_sm100": ("direct_1to1_op", "16B-aligned vectorized 1x32 packed UE8M0 quantizer"),
        "quantize_1x32_packed_narrow_sm100": ("alignment_or_dtype_fallback", "Unaligned/large-grid fallback 1x32 packed quantizer"),
        "silu_chunk_mul_quantize_1x32_narrow_sm100": ("alignment_or_dtype_fallback", "Unaligned fallback fused SwiGLU + 1x32 quantizer"),
        "quantize_1x128_lanes_sm100": ("direct_1to1_op", "16B-aligned vectorized 1x128 FP32-scale quantizer"),
        "quantize_1x128_fp32_sm100": ("alignment_or_dtype_fallback", "Unaligned/fallback 1x128 FP32-scale quantizer"),
        "quantize_1x128_packed_sm100": ("direct_1to1_op", "SM100 1x128 packed atom-scale quantizer"),
        "quantize_128x128_sm100": ("direct_1to1_op", "SM100 128x128 block-FP8 weight quantizer"),
        "repack_ue8m0_atom128x4_sm100": ("direct_1to1_op", "SM100 native 128x4 UE8M0 MXFP8 scale repacker (`repack_mxfp8_scales`)"),
        "repack_ue8m0_1x128_atom_sm100": ("direct_1to1_op", "SM100 1x128 activation scale -> 128x4 atom repacker"),
        "repack_ue8m0_128x128_atom_sm100": ("direct_1to1_op", "SM100 128x128 weight scale -> 128x4 atom repacker"),
        "quantize_1x32_grouped_gather_wide_sm100": ("direct_1to1_op", "16B-aligned MoE grouped gather + 1x32 quantizer"),
        "quantize_1x32_grouped_gather_sm100": ("alignment_or_dtype_fallback", "Unaligned/non-UE8M0 fallback MoE gather quantizer"),
        "quantize_1x32_grouped_gather_wide_se_sm100": ("moe_glue_or_grouped_variant", "16B-aligned shared-expert MoE gather quantizer"),
        "quantize_1x32_grouped_gather_se_sm100": ("alignment_or_dtype_fallback", "Fallback shared-expert MoE gather quantizer"),
        "silu_chunk_mul_quantize_1x32_grouped_sm100": ("direct_1to1_op", "MoE grouped SwiGLU + 1x32 packed quantizer"),
        # MoE glue (22): router, compact/cluster/SE routing builders, sorted builder, slot-tiles, combine
        "moe_topk_from_logits_u16_sm100": ("alignment_or_dtype_fallback", "BF16/FP16 top-k router (E > 256)"),
        "moe_topk_from_logits_f32_sm100": ("alignment_or_dtype_fallback", "FP32 top-k router (E > 256)"),
        "moe_topk_from_logits_u16_reg128_sm100": ("moe_glue_or_grouped_variant", "BF16/FP16 register top-k router (E <= 128)"),
        "moe_topk_from_logits_f32_reg128_sm100": ("moe_glue_or_grouped_variant", "FP32 register top-k router (E <= 128)"),
        "moe_topk_from_logits_u16_reg256_sm100": ("moe_glue_or_grouped_variant", "BF16/FP16 register top-k router (128 < E <= 256)"),
        "moe_topk_from_logits_f32_reg256_sm100": ("moe_glue_or_grouped_variant", "FP32 register top-k router (128 < E <= 256)"),
        "moe_build_routing_sm100": ("direct_1to1_op", "Single-CTA MoE routing builder"),
        "moe_build_routing_multi_sm100": ("moe_glue_or_grouped_variant", "Multi-CTA MoE routing builder"),
        "moe_build_routing_compact_small_sm100": ("moe_glue_or_grouped_variant", "Small-batch compact routing builder"),
        "moe_build_routing_compact_small_pdl_sm100": ("moe_glue_or_grouped_variant", "PDL-pipelined small-batch compact routing builder"),
        "moe_build_routing_compact_t256_sm100": ("moe_glue_or_grouped_variant", "256-thread compact routing builder"),
        "moe_build_routing_compact_sm100": ("moe_glue_or_grouped_variant", "General compact routing builder"),
        "moe_build_routing_compact_cluster8_sm100": ("moe_glue_or_grouped_variant", "8-CTA DSMEM cluster compact routing builder"),
        "moe_build_sorted_sm100": ("direct_1to1_op", "Sorted MoE routing builder"),
        "moe_combine_sm100": ("direct_1to1_op", "SM100 zero-SMEM MoE combine"),
        "moe_build_routing_compact_small_se_sm100": ("moe_glue_or_grouped_variant", "Shared-expert small-batch compact routing builder"),
        "moe_build_routing_compact_small_pdl_se_sm100": ("moe_glue_or_grouped_variant", "Shared-expert PDL small-batch compact routing builder"),
        "moe_build_routing_compact_t256_se_sm100": ("moe_glue_or_grouped_variant", "Shared-expert 256-thread compact routing builder"),
        "moe_build_routing_compact_se_sm100": ("moe_glue_or_grouped_variant", "Shared-expert general compact routing builder"),
        "moe_build_routing_compact_cluster8_se_sm100": ("moe_glue_or_grouped_variant", "Shared-expert 8-CTA DSMEM cluster compact routing"),
        "moe_combine_se_sm100": ("moe_glue_or_grouped_variant", "Shared-expert gated MoE combine"),
        "moe_build_slot_tiles_sm100": ("direct_1to1_op", "Slot-tile descriptor builder for SM100 persistent MoE"),
        "moe_topk_routing_compact_cta_u16_sm100": ("moe_glue_or_grouped_variant", "SM100 single-CTA fused BF16/FP16 TopK + compact MoE routing"),
        "moe_topk_routing_compact_cta_f32_sm100": ("moe_glue_or_grouped_variant", "SM100 single-CTA fused FP32 TopK + compact MoE routing"),
        "moe_topk_routing_compact_cluster8_u16_sm100": ("moe_glue_or_grouped_variant", "SM100 8-CTA DSMEM cluster fused BF16/FP16 TopK + compact MoE routing"),
        "moe_topk_routing_compact_cluster8_f32_sm100": ("moe_glue_or_grouped_variant", "SM100 8-CTA DSMEM cluster fused FP32 TopK + compact MoE routing"),
    },
    "sm_120a": {
        # Dense direct / non-TMA fallback (3)
        "dense_bf16_sm120": ("direct_1to1_op", "SM120 native BF16 dense GEMM (`linear_bf16`)"),
        "dense_bsfp8_sm120": ("alignment_or_dtype_fallback", "Non-TMA fallback BSFP8 GEMM when N%64!=0 or unaligned"),
        "dense_bsfp8_splitk_sm120": ("alignment_or_dtype_fallback", "Non-TMA fallback BSFP8 Split-K GEMM"),
        # MoE mid32 force-tile variants (4)
        "moe_grouped_bf16_mid32_sm120": ("env_or_tuning_override", "32x128 MoE grouped BF16 route via FSO_MOE_FORCE_TILE"),
        "moe_grouped_bf16_mid32x64s3_sm120": ("env_or_tuning_override", "32x64 s3 MoE grouped BF16 route via FSO_MOE_FORCE_TILE"),
        "moe_grouped_swiglu_mid32_sm120": ("env_or_tuning_override", "32x128 MoE grouped SwiGLU route via FSO_MOE_FORCE_TILE"),
        "moe_grouped_combine_mid32_sm120": ("env_or_tuning_override", "32x128 MoE grouped combine route via FSO_MOE_FORCE_TILE"),
        # MoE glue (13)
        "moe_topk_from_logits_u16_sm120": ("alignment_or_dtype_fallback", "BF16/FP16 top-k router (E > 256)"),
        "moe_topk_from_logits_f32_sm120": ("alignment_or_dtype_fallback", "FP32 top-k router (E > 256)"),
        "moe_topk_from_logits_u16_reg256_sm120": ("moe_glue_or_grouped_variant", "BF16/FP16 zero-SMEM reg256 top-k router"),
        "moe_topk_from_logits_f32_reg256_sm120": ("moe_glue_or_grouped_variant", "FP32 zero-SMEM reg256 top-k router"),
        "moe_build_routing_sm120": ("direct_1to1_op", "Single-CTA MoE routing builder"),
        "moe_build_routing_multi_sm120": ("moe_glue_or_grouped_variant", "Multi-CTA MoE routing builder"),
        "moe_build_routing_compact_small_sm120": ("moe_glue_or_grouped_variant", "Small-batch compact routing builder"),
        "moe_build_routing_compact_cta256_sm120": ("moe_glue_or_grouped_variant", "256-thread compact routing builder"),
        "moe_build_routing_compact_sm120": ("moe_glue_or_grouped_variant", "General compact routing builder"),
        "moe_build_routing_compact_cluster_sm120": ("moe_glue_or_grouped_variant", "Cluster compact routing builder"),
        "moe_build_sorted_sm120": ("direct_1to1_op", "Sorted MoE routing builder"),
        "moe_combine_small_sm120": ("moe_glue_or_grouped_variant", "Small-batch MoE combine"),
        "moe_combine_sm120": ("direct_1to1_op", "General SM120 MoE combine"),
        # Quantization (10)
        "quantize_1x32_fp32_sm120": ("direct_1to1_op", "SM120 1x32 FP32-scale activation quantizer"),
        "quantize_1x32_packed_sm120": ("direct_1to1_op", "SM120 1x32 packed UE8M0 quantizer"),
        "silu_chunk_mul_quantize_1x32_sm120": ("direct_1to1_op", "SM120 fused SwiGLU + 1x32 packed quantizer"),
        "quantize_1x128_fp32_sm120": ("direct_1to1_op", "SM120 1x128 FP32-scale activation quantizer"),
        "quantize_1x128_packed_sm120": ("direct_1to1_op", "SM120 1x128 packed UE8M0 quantizer"),
        "quantize_128x128_sm120": ("direct_1to1_op", "SM120 128x128 block-FP8 weight quantizer"),
        "repack_ue8m0_per_row_sm120": ("direct_1to1_op", "SM120 per-row UE8M0 scale repacker"),
        "repack_ue8m0_expand_n_sm120": ("direct_1to1_op", "SM120 128x128 weight-scale N-expander"),
        "quantize_1x32_grouped_gather_sm120": ("direct_1to1_op", "SM120 MoE grouped gather + 1x32 quantizer"),
        "silu_chunk_mul_quantize_1x32_grouped_sm120": ("direct_1to1_op", "SM120 MoE grouped SwiGLU + 1x32 quantizer"),
        # P2P Comm (5)
        "p2p_selftest_sm120": ("direct_1to1_op", "2-GPU PCIe P2P connectivity & latency selftest"),
        "p2p_allreduce_sm120": ("direct_1to1_op", "2-GPU PCIe P2P all_reduce / reduce_scatter"),
        "p2p_allreduce_rmsnorm_sm120": ("direct_1to1_op", "2-GPU PCIe P2P all_reduce + fused residual/RMSNorm"),
        "moe_combine_p2p_sm120": ("direct_1to1_op", "2-GPU fused MoE combine + P2P all_reduce"),
        "moe_combine_p2p_rmsnorm_sm120": ("direct_1to1_op", "2-GPU fused MoE combine + P2P all_reduce + RMSNorm"),
    },
}


def _gate7_dynamic_sweep_sm90() -> set[str]:
    """Layer 2 dynamic CPU routing sweep over SM90 dense & MoE GEMM selectors."""
    if str(PYTHON_DIR) not in sys.path:
        sys.path.insert(0, str(PYTHON_DIR))
    from fish_scales_ops._core.device_ctx import DeviceContext
    from fish_scales_ops._core.loader import get_tuning_table
    from fish_scales_ops._ops.dense import sm90 as d90
    from fish_scales_ops._ops.moe import sm90 as m90

    reached: set[str] = set()
    t90 = get_tuning_table(9)
    ctx_h200 = DeviceContext(0, 9, 0, 132, 232448, "NVIDIA H200")
    cap1, cap2 = ctx_h200.sm90_cluster_caps()

    Ms = (1, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 60, 64, 72, 80, 96, 104, 112, 128, 136, 160, 192, 256, 384, 512, 533, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384)
    Ns = (128, 192, 256, 320, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560, 2880, 3072, 3584, 3776, 4096, 4224, 5120, 6144, 7168, 8192, 9216, 10240, 12288, 16384, 20480, 24576, 28672)
    Ks = (128, 256, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192, 9728, 12288, 16384, 24576, 32768, 49152)

    for M in Ms:
        for N in Ns:
            for K in Ks:
                p2 = d90._pick_splitk2(M, N, K, 132, cap1, "rule", 0, False, 128, 32, 6)
                if p2 is not None:
                    reached.add(p2[0])
                    continue
                p1 = d90._pick_splitk1(M, N, K, 132, cap1, cap2, "rule", 0, False, 4, 4, 3, 4)
                if p1 is not None:
                    reached.add(p1[0])
                    continue
                pc = d90._pick_swapab_c1(M, N, K, 132, 0, 0, 128)
                if pc is not None:
                    reached.add(pc[0])
                    continue
                rn = d90._pick_normal_cached(M, N, K, 132)
                kn = rn[0]
                reached.add(kn)
                if kn in d90._NOEPI_MAP:
                    reached.add(d90._NOEPI_MAP[kn])
                if kn in d90._BGELU_MAP:
                    reached.add(d90._BGELU_MAP[kn])

    # H100 PCIe (114 SMs) normal tile regime (e.g. 128x64_c2x1_s8) & swap_max_m=128 override (64x64)
    for M in (256, 1024, 4096, 8192):
        for N in (128, 192, 256, 512):
            kn = d90._pick_normal_cached(M, N, 1024, 114)[0]
            reached.add(kn)
            if kn in d90._NOEPI_MAP:
                reached.add(d90._NOEPI_MAP[kn])
    for K in (4096, 32768):
        pc_ov = d90._pick_swapab_c1(112, 2880, K, 132, 128, 0, 128)
        if pc_ov is not None:
            reached.add(pc_ov[0])

    # SM90 dense SwiGLU route
    for M in (1, 16, 17, 32):
        ok, bt, _ = d90.select_dense_swiglu_route(132, M, 9728, 4096, t90)
        if ok:
            reached.add(f"dense_bsfp8_gemm_swapab_swiglu_128x{bt}_s4_sm90")
            reached.add(f"dense_bsfp8_gemm_swapab_pair_128x{bt}_s4_sm90")

    # SM90 MoE grouped GEMM routes (masked, contig, 2wg, swapab, pair, swiglu + split)
    reached.update(
        (
            "moe_grouped_masked_64x128_s8_sm90",
            "moe_grouped_masked_128x128_s5_sm90",
            "moe_grouped_contig_64x128_s8_sm90",
            "moe_contig_2wg_64x128_s4_sm90",
            "moe_contig_2wg_swiglu_64x128_s5_sm90",
        )
    )
    for bn in (16, 32, 64):
        for ctas in (1, 2):
            if (bn, ctas) in m90._SWAPAB_KERNELS:
                reached.add(m90._SWAPAB_KERNELS[(bn, ctas)])
            if (bn, ctas) in m90._SWAPAB_SWIGLU_KERNELS:
                reached.add(m90._SWAPAB_SWIGLU_KERNELS[(bn, ctas)])
        if bn in m90._SWAPAB_PAIR_KERNELS:
            reached.add(m90._SWAPAB_PAIR_KERNELS[bn])
        for p_max, inter in ((8, 512), (32, 1024), (128, 2048)):
            if m90._use_swapab_split(p_max, inter, bn, 132) and bn in m90._SWAPAB_SPLIT_KERNELS:
                reached.add(m90._SWAPAB_SPLIT_KERNELS[bn])

    return reached


def _gate7_dynamic_sweep_sm100() -> set[str]:
    """Layer 2 dynamic CPU routing sweep over SM100 dense, quant, qout, MoE GEMM, and GDN selectors."""
    if str(PYTHON_DIR) not in sys.path:
        sys.path.insert(0, str(PYTHON_DIR))
    from fish_scales_ops._core.device_ctx import DeviceContext
    from fish_scales_ops._ops.dense import sm100 as d100
    from fish_scales_ops._ops.moe import sm100 as m100
    from fish_scales_ops._ops.quant.sm100 import _silu_1x32_wide_plan

    reached: set[str] = set()
    host = d100.get_tuning_table(10)["host_family_select"]
    for rows in (1, 16, 24, 25, 32, 33, 128, 257):
        for ue8m0 in (True, False):
            name, _ = _silu_1x32_wide_plan(rows, 72, ue8m0, host.get("silu_1x32_decode_max_m", 0))
            reached.add(name)

    ctxs = (
        DeviceContext(0, 10, 3, 148, 232448, "NVIDIA B300"),
        DeviceContext(0, 10, 0, 132, 232448, "NVIDIA B200"),
    )
    Ms = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 16640)
    Ns = (128, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 8192, 9216, 10240, 12288, 16384, 20480)
    Ks = (128, 256, 512, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 8192, 9728, 12288, 16384)

    for ctx in ctxs:
        for M in Ms:
            for N in Ns:
                qkn, _ = d100._sm100_pick_qout_kernel(M, N, ctx.sm_count)
                reached.add(qkn)
                for K in Ks:
                    for epi, res, act in ((False, False, 0), (True, False, 0), (True, True, 0), (True, False, 1)):
                        kn, _, _ = d100._sm100_pick_dense_kernel(
                            M, N, K, epi, ctx, has_res=res, act_code=act
                        )
                        reached.add(kn)

    # Reach the packed-weight variants through the same cached planner used
    # by eager launches. Include the unpadded output projection N=12352.
    for ctx in ctxs:
        for M in (8, 16, 32, 64, 256, 384, 512, 768, 2048, 4096):
            for N in (2048, 4096, 4864, 5120, 7680, 9216, 12288, 12352):
                for K in (512, 2048, 4096):
                    for epi in (False, True):
                        reached.add(d100.plan_sm100_dense(
                            M, N, K, ctx=ctx, dtype="mxfp4", has_bias=epi
                        ).kernel_id)
                if N % 128 == 0:
                    reached.add(d100.plan_sm100_dense(
                        M, N, 512, ctx=ctx, dtype="mxfp4", quantized=True
                    ).kernel_id)

    # SM100 MoE GEMM dispatch (slot vs prefill + fused FC1+FC2, MXFP8 & MXFP4)
    for fp4 in (False, True):
        wsuf = "_fp4" if fp4 else ""
        reached.add(f"sm100_moe_fused_fc1_fc2{wsuf}")
        for fused_sw in (False, True):
            for m_cap, exp_m, n_w in (
                (16, 4, 1024),
                (64, 16, 2048),
                (256, 128, 128 * 3),
                (256, 128, 128 * 5),
                (256, 128, 2048),
            ):
                dec = m100._sm100_slot_route_decision(
                    m_cap, n_w, 2048, 64, 32, fused_sw, True, exp_m, 148, fp4_weights=fp4
                )
                if dec == "slot":
                    reached.add(f"sm100_moe_slot_{'swiglu' if fused_sw else 'plain'}{wsuf}")
                elif dec == "cascade":
                    tn = m100._sm100_prefill_tile_n(n_w, 2048, m_cap, exp_m)
                    reached.add(f"sm100_moe_prefill_128x{tn}_{'swiglu' if fused_sw else 'plain'}{wsuf}")

    # SM100 GDN decode & conv1d dispatch (state_bf16 x fused_rmsnorm x B <= 16 c4 split)
    reached.add("sm100_gdn_conv1d_update")
    for state_bf16 in (False, True):
        dt = "bf16" if state_bf16 else "fp32"
        reached.add(f"sm100_gdn_decode_{dt}_plain")
        for B in (4, 64):
            use_c4 = B <= 16
            reached.add(f"sm100_gdn_decode_{dt}_rmsnorm{'_c4' if use_c4 else ''}")

    return reached


def _gate7_dynamic_sweep_sm120() -> set[str]:
    """Layer 2 dynamic CPU routing sweep over SM120 dense, MoE grouped, and attention selectors."""
    if str(PYTHON_DIR) not in sys.path:
        sys.path.insert(0, str(PYTHON_DIR))
    from fish_scales_ops._core.device_ctx import DeviceContext
    from fish_scales_ops._ops.dense import base as dbase, sm120 as d120
    from fish_scales_ops._ops.moe import sm120 as m120

    reached: set[str] = set()
    ctx = DeviceContext(0, 12, 0, 170, 101376, "NVIDIA GeForce RTX 5090")

    Ms = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 144, 160, 192, 256, 384, 512, 768, 1024, 2048, 4096, 8192)
    Ns = (128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 8192, 9216, 10240, 12288, 16384)
    Ks = (128, 256, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 8192, 9728, 12288, 16384)

    for M in Ms:
        for N in Ns:
            for K in Ks:
                tm, tn, _, min_blocks, sk_mxfp8, _, _ = d120.plan_mxfp8_dense(M, N, K, ctx)
                if sk_mxfp8 > 1:
                    reached.add(d120._MXFP8_SPLITK_KERNELS[(tm, tn)])
                    reached.add("dense_splitk_reduce_bf16_sm120")
                    reached.add("dense_splitk_reduce_bf16p_sm120")
                    reached.add("dense_splitk_reduce_quant_sm120")
                    if d120.select_dense_norm_route_sm120(M, N, K, True, True, ctx):
                        reached.add("dense_splitk_reduce_rmsnorm_sm120")
                else:
                    if (tm, tn) in d120._MXFP8_DP_BF16_KERNELS:
                        if tm == 32 and tn == 64 and min_blocks == 1:
                            reached.add("dense_mxfp8_bf16_32x64_bk128_sm120")
                            reached.add("dense_mxfp8_quant_32x64_bk128_sm120")
                        else:
                            reached.add(d120._MXFP8_DP_BF16_KERNELS[(tm, tn)])
                            reached.add(d120._MXFP8_DP_QUANT_KERNELS[(tm, tn)])
                    elif (tm, tn) == (256, 128):
                        reached.add("dense_mxfp8_bf16_256x128_sm120")
                    else:
                        reached.add("dense_mxfp8_bf16_sm120")
                        reached.add("dense_mxfp8_quant_sm120")

                tm2, tn2, sk2, _ = d120.plan_bsfp8_tma_dense(M, N, K, ctx)
                if sk2 > 1:
                    reached.add(d120._BSFP8_SPLITK_KERNELS[(tm2, tn2)])
                elif (tm2, tn2) in d120._BSFP8_DP_KERNELS:
                    reached.add(d120._BSFP8_DP_KERNELS[(tm2, tn2)])
                elif (tm2, tn2) == (256, 128):
                    reached.add("dense_bsfp8_256x128_sm120")
                else:
                    reached.add("dense_bsfp8_128x128_sm120")

                if M <= 64:
                    plan = dbase._plan_smallm_launch(M, N, K, ctx.sm_count)
                    reached.add(d120._SMALLM_BF16X_KERNELS[plan.variant])
                    reached.add(d120._SMALLM_PREQUANT_KERNELS[plan.variant])

    # Exercise the same packed-weight planner that selects the BF16 and prequantized launches.
    for M, N, K in (
        (1, 2048, 2048), (8, 12352, 2048), (9, 256, 512), (16, 2048, 2048),
        (64, 2048, 4096), (128, 2048, 2048), (256, 2048, 512), (512, 2048, 512),
        (1024, 2048, 512), (2048, 16384, 256),
    ):
        for bf16x, quantized in ((False, False), (True, False), (False, True)):
            if quantized and N % 128:
                continue
            plan = d120.plan_sm120_dense(M, N, K, ctx=ctx, dtype="mxfp4", bf16x=bf16x, quantized=quantized)
            reached.add(plan.kernel_id)

    # SM120 MoE grouped routes
    for m_cap, exp_m, n, mag in (
        (4, 2, 2048, 8),
        (8, 4, 2048, 32),
        (16, 8, 2048, 32),
        (64, 64, 2048, 32),
        (192, 192, 2048, 32),
        (512, 512, 2048, 32),
    ):
        route, _, _, _ = m120._resolve_moe_grouped_route(m_cap, exp_m, 64, mag)
        for is_sw, rmap in (
            (False, m120._BF16_3D_ROUTES),
            (True, m120._SWIGLU_3D_ROUTES),
            (False, m120._COMBINE_3D_ROUTES),
            (False, m120._BF16_3D_FP4_ROUTES),
            (True, m120._SWIGLU_3D_FP4_ROUTES),
        ):
            r_eff = m120._pick_decode_wide(route, m_cap, n, mag, ctx.sm_count, is_sw)
            if r_eff == "prefill":
                if rmap is m120._BF16_3D_FP4_ROUTES:
                    reached.update(("moe_grouped_compact_bf16_sm120_fp4", "moe_grouped_masked_bf16_sm120_fp4"))
                elif rmap is m120._SWIGLU_3D_FP4_ROUTES:
                    reached.update(("moe_grouped_compact_swiglu_sm120_fp4", "moe_grouped_masked_swiglu_sm120_fp4"))
                elif rmap is m120._BF16_3D_ROUTES:
                    reached.update(("moe_grouped_compact_bf16_sm120", "moe_grouped_masked_bf16_sm120"))
                elif rmap is m120._SWIGLU_3D_ROUTES:
                    reached.update(("moe_grouped_compact_swiglu_sm120", "moe_grouped_masked_swiglu_sm120"))
                else:
                    reached.update(("moe_grouped_compact_combine_sm120", "moe_grouped_masked_combine_sm120"))
            else:
                reached.add(rmap[r_eff][0])

    # SM120 MXFP8 Attention (D in {32, 64, 128, 256} across prefill, paged prefill, static & dynamic split-K decode)
    from fish_scales_ops._ops.attention.sm120 import DecodeSM120

    dec120 = DecodeSM120(ctx)
    for d in (32, 64, 128, 256):
        reached.add(f"mxfp8_attn_fwd_d{d}_sm120")
        reached.add(f"mxfp8_attn_paged_d{d}_sm120")
        lp_static = dec120.plan(B=4, H_q=32, H_kv=8, D=d, max_blocks=128, dynamic_split=False)
        reached.add(lp_static.kernel_id)
        lp_dyn = dec120.plan(B=4, H_q=32, H_kv=8, D=d, max_blocks=128, dynamic_split=True)
        reached.add(lp_dyn.kernel_id)
        planner_k = lp_dyn.get_extra("planner_kernel")
        if planner_k:
            reached.add(str(planner_k))

    return reached


_GATE7_DYNAMIC_SWEEPS = {
    "sm_90a": _gate7_dynamic_sweep_sm90,
    "sm_100f": _gate7_dynamic_sweep_sm100,
    "sm_120a": _gate7_dynamic_sweep_sm120,
}


def gate_manifest_reachability(
    fso_pkg_dir: pathlib.Path | None = None,
    *,
    strict: bool | None = None,
) -> tuple[bool, str]:
    """3-Layer Gate 7: L1 Static AST + L2 Dynamic Dispatch Sweeps + L3 Justification Completeness."""
    del strict  # Always strictly enforced; zero dead-cubin exemptions permitted.
    import build.aot_build as aot_build

    pkg_root = fso_pkg_dir if fso_pkg_dir is not None else (PYTHON_DIR / "fish_scales_ops")
    run_dynamic = fso_pkg_dir is None

    lines: list[str] = []
    failures: list[str] = []
    for arch in ("sm_90a", "sm_100f", "sm_120a"):
        specs = aot_build._load_arch_kernels(arch)
        spec_names = {s.name for s in specs}

        # Layer 1: Static Reachability (AST literals & closed-enum f-strings)
        exact_literals, fstr_patterns = _collect_arch_reachability(pkg_root, arch)
        l1_dead = [
            s.name
            for s in specs
            if not _kernel_reachable_for_arch(s.name, exact_literals, fstr_patterns)
        ]
        if l1_dead:
            failures.extend(f"L1_STATIC:{arch}:{name}" for name in l1_dead)

        if not run_dynamic:
            lines.append(f"  {arch}: {len(specs)} manifest kernels, L1_dead={len(l1_dead)}")
            continue

        # Layer 2: Dynamic Dispatch Reachability (CPU routing sweeps)
        l2_reached = _GATE7_DYNAMIC_SWEEPS[arch]() & spec_names

        # Layer 3: Justification / Manifest Completeness Check
        l3_table = _GATE7_LAYER3_JUSTIFICATIONS.get(arch, {})
        l3_names = set(l3_table.keys())

        # Validate every Layer 3 entry: valid category, non-empty reason, exists in manifest,
        # and no SM90/SM100 dense selector kernels hiding in Layer 3.
        dense_names = {s.name for s in specs if s.family == "dense"}
        for kname, (cat, reason) in sorted(l3_table.items()):
            if kname not in spec_names:
                failures.append(f"L3_STALE:{arch}:{kname}")
            if cat not in _GATE7_ALLOWED_CATEGORIES or not reason.strip():
                failures.append(f"L3_INVALID_META:{arch}:{kname}")
            if arch in ("sm_90a", "sm_100f") and kname in dense_names:
                failures.append(f"L3_FORBIDDEN_DENSE:{arch}:{kname}")
            if kname in l2_reached:
                failures.append(f"L3_REDUNDANT:{arch}:{kname}")

        # Any manifest kernel NOT reached by Layer 2 AND NOT explicitly justified in Layer 3 fails!
        l2_l3_uncovered = sorted(spec_names - l2_reached - l3_names)
        if l2_l3_uncovered:
            failures.extend(f"L2_SHADOWED_OR_UNCOVERED:{arch}:{name}" for name in l2_l3_uncovered)

        lines.append(
            f"  {arch}: {len(specs)} manifest kernels | "
            f"L1_static_dead={len(l1_dead)} | "
            f"L2_dynamic_reached={len(l2_reached)}/{len(specs)} | "
            f"L3_justified={len(l3_names & spec_names)} | "
            f"uncovered={len(l2_l3_uncovered)}"
        )

    if failures:
        return False, "\n".join(lines) + "\nUNREACHABLE / GATE7 FAILURES: " + ", ".join(failures)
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
