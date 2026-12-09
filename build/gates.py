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
TUNED_FILES: tuple[tuple[pathlib.Path, pathlib.Path], ...] = (
    (ROOT / "tuned" / "sm120a.json", LIB_DIR / "kernels_meta.json"),
    (ROOT / "tuned" / "sm100.json", LIB_DIR / "kernels_meta_sm100.json"),
    (ROOT / "tuned" / "sm90a.json", LIB_DIR / "kernels_meta_sm90a.json"),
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
    return r.returncode == 0, out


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
    msgs: list[str] = []
    all_errs: list[str] = []
    for tuned_path, meta_path in TUNED_FILES:
        if not tuned_path.exists():
            continue
        tuning = json.loads(tuned_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        errs = validate_tuning(tuning, meta)
        if errs:
            all_errs.extend(f"{tuned_path.name}: {e}" for e in errs)
        else:
            n_k = len(meta["kernels"]) if meta else 0
            msgs.append(f"tuned/{tuned_path.name} valid (provenance ok, aligned with {n_k} AOT kernels)")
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


def _parse_cuobjdump_res(cuobjdump: str, cubin_path: pathlib.Path) -> tuple[str, int, int, int, int, str | None]:
    r = subprocess.run([cuobjdump, "-res-usage", str(cubin_path)], capture_output=True, text=True)
    if r.returncode != 0:
        return "", 0, 0, 0, 0, f"cuobjdump failed: {r.stderr.strip()}"
    func_m = re.search(r"Function\s+([^\s:]+):", r.stdout)
    reg_m = re.search(r"REG:(\d+)", r.stdout)
    stack_m = re.search(r"STACK:(\d+)", r.stdout)
    local_m = re.search(r"LOCAL:(\d+)", r.stdout)
    smem_m = re.search(r"SHARED:(\d+)", r.stdout)
    if not reg_m:
        return "", 0, 0, 0, 0, f"could not parse REG from cuobjdump:\n{r.stdout}"
    func = func_m.group(1) if func_m else ""
    reg = int(reg_m.group(1))
    stack = int(stack_m.group(1)) if stack_m else 0
    local = int(local_m.group(1)) if local_m else 0
    smem = int(smem_m.group(1)) if smem_m else 0
    return func, reg, stack, local, smem, None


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
    meta_paths = [mp for _, mp in TUNED_FILES if mp.exists()]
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
            dense_hashes: dict[str, list[str]] = {}
            for kname, kinfo in sorted(meta["kernels"].items()):
                cubin = ROOT / kinfo["cubin"]
                if not cubin.exists():
                    failures.append(f"{kname}: missing cubin {cubin}")
                    continue
                c_func, reg, stack, local, smem, err = _parse_cuobjdump_res(cuobjdump, cubin)
                if err:
                    failures.append(f"{kname}: {err}")
                    continue

                # Also audit the embedded CUDA ELF inside the linked .o artifact so
                # stale/clobbered standalone .cubin files can NEVER mask .o violations.
                obj_rel = kinfo.get("obj")
                obj_path = (ROOT / obj_rel) if obj_rel else cubin.with_suffix(".o")
                o_mismatch = ""
                if obj_path.exists():
                    elf_bytes = _extract_embedded_cuda_elf(obj_path)
                    if elf_bytes is None:
                        failures.append(f"{kname}: no embedded EM_CUDA ELF in {obj_path}")
                        continue
                    extracted = tmp_path / f"{kname}.obj.cubin"
                    extracted.write_bytes(elf_bytes)
                    o_func, o_reg, o_stack, o_local, _, o_err = _parse_cuobjdump_res(cuobjdump, extracted)
                    if o_err:
                        failures.append(f"{kname}: .o {o_err}")
                        continue
                    if (o_func, o_reg, o_stack, o_local) != (c_func, reg, stack, local):
                        o_mismatch = (
                            f"OBJ_CUBIN_MISMATCH(.o={o_func} REG={o_reg}/S={o_stack}/L={o_local} "
                            f"vs .cubin={c_func} REG={reg}/S={stack}/L={local})"
                        )
                        failures.append(f"{kname}: {o_mismatch}")
                    # Use the linked .o numbers as ground truth for cap enforcement
                    reg, stack, local, c_func = o_reg, o_stack, o_local, o_func

                for tok in _expected_symbol_tokens(kname):
                    if tok not in c_func:
                        failures.append(f"{kname}: expected symbol token {tok!r} not in {c_func!r}")

                sha = hashlib.sha256(cubin.read_bytes()).hexdigest()
                dense_hashes.setdefault(sha, []).append(kname)

                unwaited_str = ""
                unwaited_cnt = 0
                c7514_bad = False
                bra_u_any = 0
                if arch.startswith("sm_90") and kinfo.get("family") in ("dense", "moe_gemm"):
                    rs = subprocess.run([cuobjdump, "-sass", str(cubin)], capture_output=True, text=True)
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


def _kernel_reachable_in_ops(kname: str, ops_src: str) -> bool:
    """Return True iff `kname` is referenced directly or via a known _ops/ f-string dispatch pattern."""
    if kname in ops_src:
        return True
    for suf in ("_id", "_epi"):
        if kname.endswith(suf) and (kname[: -len(suf)] + "{suf}") in ops_src:
            return True
    base = kname[:-4] if kname.endswith("_fp4") else kname
    if re.match(r"^sm100_moe_(slot_(plain|swiglu)|fused_fc1_fc2)$", base):
        return (base + "{wsuf}") in ops_src or base in ops_src
    if re.match(r"^sm100_moe_prefill_128x(128|192|256)_(plain|swiglu)$", base):
        return "sm100_moe_prefill_128x{" in ops_src
    m = re.match(r"^(.+)_(sm90|sm100|sm120)$", kname)
    if m:
        stem = m.group(1)
        if f"{stem}_{{" in ops_src or f"{stem}_sm{{" in ops_src:
            return True
        if stem.startswith("moe_topk_from_logits_") and "moe_topk_from_logits_" in ops_src:
            return True
        m2 = re.match(r"^(mxfp8_(?:attn_fwd|attn_paged|decode_paged)_d)(32|64|128|256)$", stem)
        if m2 and (m2.group(1) + "{") in ops_src:
            return True
    return False


def gate_manifest_reachability() -> tuple[bool, str]:
    """Ensure zero dead / unrouted AOT cubins exist in any architecture manifest."""
    import build.aot_build as aot_build

    ops_root = PYTHON_DIR / "fish_scales_ops" / "_ops"
    ops_src = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted(ops_root.rglob("*.py"))
    )
    lines: list[str] = []
    dead_all: list[str] = []
    for arch in ("sm_90a", "sm_100f", "sm_120a"):
        specs = aot_build._load_arch_kernels(arch)
        dead = [s.name for s in specs if not _kernel_reachable_in_ops(s.name, ops_src)]
        lines.append(f"  {arch}: {len(specs)} manifest kernels, {len(dead)} unreachable")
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
