#!/usr/bin/env python3
"""Offline CPU-only multi-arch AOT builder for fish-scales-ops V2 (sm_90a / sm_100f / sm_103a / sm_120a).

Compiles every kernel declared in the target arch manifest in parallel into its
own PIC object file (.o) + .cubin + .ptx using content-hash caching, links them
into python/fish_scales_ops/_lib/libfso_kernels_<family>.so, bundles
libcute_dsl_runtime.so (zero `import cutlass` at runtime), emits
kernels_meta*.json, copies tuned/<family>.json, seals the bundle atomically, and
generates python/fish_scales_ops/include/fso/activation_contract.h.

Usage:
    CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py [--arch sm_90a|sm_100f|sm_103a|sm_120a] [--jobs 8] [--force] [--family quant]
"""
from __future__ import annotations

import argparse
import ast
import collections
import concurrent.futures
import dataclasses
import enum
import functools
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import multiprocessing as mp
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback
import types
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spec.quant_contract import write_activation_contract_h  # noqa: E402

ARCH = "sm_120a"
LIB_DIR = ROOT / "python" / "fish_scales_ops" / "_lib"
HEADER_PATH = ROOT / "python" / "fish_scales_ops" / "include" / "fso" / "activation_contract.h"
BUNDLE_VERSION = 1
CACHE_ISO_VERSION = 3

_ARCH_CONFIGS: dict[str, dict[str, Any]] = {
    "sm_120a": {
        "manifest_mod": "build.manifest",
        "manifest_attr": "SM120_KERNELS",
        "so_name": "libfso_kernels_sm120a.so",
        "meta_name": "kernels_meta.json",
        "tuned_src": ROOT / "tuned" / "sm120a.json",
        "tuned_dst": "tuned_sm120a.json",
        "common_dirs": (ROOT / "kernels" / "common",),
    },
    "sm_90a": {
        "manifest_mod": "build.manifest_sm90",
        "manifest_attr": "SM90_KERNELS",
        "so_name": "libfso_kernels_sm90a.so",
        "meta_name": "kernels_meta_sm90a.json",
        "tuned_src": ROOT / "tuned" / "sm90a.json",
        "tuned_dst": "tuned_sm90a.json",
        "common_dirs": (ROOT / "kernels" / "sm90",),
    },
    "sm_100f": {
        "manifest_mod": "build.manifest_sm100",
        "manifest_attr": "SM100_KERNELS",
        "so_name": "libfso_kernels_sm100.so",
        "meta_name": "kernels_meta_sm100.json",
        "tuned_src": ROOT / "tuned" / "sm100.json",
        "tuned_dst": "tuned_sm100.json",
        "common_dirs": (ROOT / "kernels" / "common", ROOT / "kernels" / "sm100"),
    },
    "sm_103a": {
        "manifest_mod": "build.manifest_sm100",
        "manifest_attr": "SM100_KERNELS",
        "so_name": "libfso_kernels_sm103a.so",
        "meta_name": "kernels_meta_sm103a.json",
        "tuned_src": ROOT / "tuned" / "sm100.json",
        "tuned_dst": "tuned_sm100.json",
        "common_dirs": (ROOT / "kernels" / "common", ROOT / "kernels" / "sm100"),
    },
}


def _file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _stage_bytes(dst: pathlib.Path, data: bytes, mode: int = 0o644) -> pathlib.Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.", suffix=".tmp")
    tmp_path = pathlib.Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        return tmp_path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _stage_copy_file(src: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = pathlib.Path(tmp_str)
    try:
        shutil.copy2(src, tmp_path)
        with tmp_path.open("rb") as fh:
            os.fsync(fh.fileno())
        return tmp_path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_bytes(dst: pathlib.Path, data: bytes, mode: int = 0o644) -> None:
    tmp_path = _stage_bytes(dst, data, mode=mode)
    try:
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(dst: pathlib.Path, text: str, mode: int = 0o644) -> None:
    _atomic_write_bytes(dst, text.encode("utf-8"), mode=mode)


def _atomic_copy_file(src: pathlib.Path, dst: pathlib.Path) -> None:
    tmp_path = _stage_copy_file(src, dst)
    try:
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _dsl_version_fast() -> str:
    """Resolve CuTe-DSL package version without importing `cutlass`."""
    try:
        return importlib.metadata.version("nvidia-cutlass-dsl")
    except importlib.metadata.PackageNotFoundError:
        try:
            import cutlass

            return str(cutlass.__version__)
        except Exception:
            return "cutlass:unavailable"


def _compile_options(arch: str) -> str:
    return f"--gpu-arch {arch} --enable-tvm-ffi --keep-ptx --keep-cubin"


@functools.lru_cache(maxsize=1)
def _ptxas_version_fast() -> str:
    """Resolve ptxas/CUDA toolkit release signature for build cache keys."""
    ptxas = shutil.which("ptxas")
    if ptxas is None:
        cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
        cand = pathlib.Path(cuda_home) / "bin" / "ptxas"
        if cand.exists():
            ptxas = str(cand)
    if ptxas is None:
        return "ptxas:unavailable"
    try:
        res = subprocess.run([ptxas, "--version"], capture_output=True, text=True, timeout=5)
        if res.returncode != 0:
            return f"ptxas:rc={res.returncode}"
        lines = [ln.strip() for ln in (res.stdout + "\n" + res.stderr).splitlines() if ln.strip()]
        sig_lines = [ln for ln in lines if ("release " in ln.lower() or ln.startswith("Build "))]
        return " | ".join(sig_lines) if sig_lines else " | ".join(lines[-2:])
    except Exception:
        return "ptxas:error"


def _load_arch_kernels(arch: str):
    cfg = _ARCH_CONFIGS[arch]
    mod = importlib.import_module(cfg["manifest_mod"])
    return getattr(mod, cfg["manifest_attr"])


def _resolve_module_path(module_name: str, root: pathlib.Path) -> pathlib.Path | None:
    rel = pathlib.Path(*module_name.split("."))
    py_file = root / rel.with_suffix(".py")
    if py_file.is_file():
        return py_file
    pkg_init = root / rel / "__init__.py"
    if pkg_init.is_file():
        return pkg_init
    return None


def _resolve_import_target(
    cur_module: str, is_pkg: bool, level: int, mod_name: str | None
) -> str | None:
    if level == 0:
        return mod_name
    parts = cur_module.split(".")
    base = parts if is_pkg else parts[:-1]
    up = level - 1
    if up > len(base):
        return None
    prefix = base[: len(base) - up] if up > 0 else base
    if mod_name:
        prefix = prefix + mod_name.split(".")
    return ".".join(prefix) if prefix else None


@functools.lru_cache(maxsize=512)
def _cached_ast_imports(
    path_str: str, mtime_ns: int, size: int, cur_mod: str, is_pkg: bool
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    del mtime_ns, size
    path = pathlib.Path(path_str)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=path_str)
    out: list[tuple[str, tuple[str, ...]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(("kernels", "spec")):
                    out.append((alias.name, ()))
        elif isinstance(node, ast.ImportFrom):
            base_target = _resolve_import_target(cur_mod, is_pkg, node.level, node.module)
            if base_target and base_target.startswith(("kernels", "spec")):
                names = tuple(a.name for a in node.names if a.name != "*")
                out.append((base_target, names))
    return tuple(out)


def _kernel_dependency_files(
    module_name: str, root: pathlib.Path | None = None
) -> tuple[pathlib.Path, ...]:
    """Discover the exact transitive in-repo Python dependency files of `module_name` via AST."""
    base_root = ROOT if root is None else root
    visited_mods: set[str] = set()
    files: set[pathlib.Path] = set()
    queue: list[str] = [module_name]

    while queue:
        cur = queue.pop()
        if cur in visited_mods:
            continue
        visited_mods.add(cur)
        path = _resolve_module_path(cur, base_root)
        if path is None:
            continue
        files.add(path)
        is_pkg = path.name == "__init__.py"
        try:
            st = path.stat()
            imps = _cached_ast_imports(str(path), st.st_mtime_ns, st.st_size, cur, is_pkg)
        except Exception:
            continue
        for base_target, names in imps:
            queue.append(base_target)
            for nm in names:
                sub_mod = f"{base_target}.{nm}"
                if _resolve_module_path(sub_mod, base_root) is not None:
                    queue.append(sub_mod)

    return tuple(sorted(files))


@functools.lru_cache(maxsize=256)
def _cached_ast_module_defs(
    path_str: str, root_str: str, content_sha256: bytes
) -> tuple[dict[str, tuple[str, tuple[str, ...]]], dict[str, tuple[str, str]]]:
    """Return cached top-level symbol `(ast_dump, referenced_names)` and imported aliases."""
    del content_sha256
    py_path = pathlib.Path(path_str)
    base_root = pathlib.Path(root_str)
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=path_str)
    defs: dict[str, tuple[str, tuple[str, ...]]] = {}
    imports: dict[str, tuple[str, str]] = {}
    for node in tree.body:
        names_bound: list[str] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names_bound.append(node.name)
        elif isinstance(node, ast.Assign):
            names_bound.extend(tgt.id for tgt in node.targets if isinstance(tgt, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names_bound.append(node.target.id)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mod_name = node.module
            if node.level > 0 and py_path.is_relative_to(base_root):
                rel_parts = py_path.relative_to(base_root).with_suffix("").parts
                cur_mod = ".".join(rel_parts)
                resolved = _resolve_import_target(cur_mod, py_path.name == "__init__.py", node.level, node.module)
                if resolved:
                    mod_name = resolved
            if mod_name.startswith(("build.", "spec.", "kernels.")):
                for alias in node.names:
                    if alias.name != "*":
                        as_name = alias.asname or alias.name
                        imports[as_name] = (mod_name, alias.name)
        if names_bound:
            dumped = ast.dump(node, include_attributes=False)
            refs = tuple(sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name)}))
            for nm in names_bound:
                defs[nm] = (dumped, refs)
    return defs, imports


def _load_ast_module_defs(
    mod_path: pathlib.Path, base_root: pathlib.Path
) -> tuple[dict[str, tuple[str, tuple[str, ...]]], dict[str, tuple[str, str]]]:
    content_sha256 = hashlib.sha256(mod_path.read_bytes()).digest()
    return _cached_ast_module_defs(str(mod_path), str(base_root), content_sha256)


def _hash_code_object(
    code_obj: types.CodeType,
    h: Any,
    enqueue_callable: Any,
    seen_containers: set[int],
) -> None:
    """Deterministically hash a Python code object without memory addresses or line numbers."""
    h.update(b"code{")
    header = (
        code_obj.co_name,
        getattr(code_obj, "co_qualname", code_obj.co_name),
        code_obj.co_argcount,
        getattr(code_obj, "co_posonlyargcount", 0),
        code_obj.co_kwonlyargcount,
        code_obj.co_flags,
        code_obj.co_names,
        code_obj.co_varnames,
        code_obj.co_freevars,
        code_obj.co_cellvars,
    )
    h.update(json.dumps(header).encode("utf-8"))
    h.update(b"|bc:")
    h.update(code_obj.co_code)
    h.update(b"|consts:")
    _hash_canonical_value(code_obj.co_consts, h, enqueue_callable, seen_containers)
    h.update(b"}")


def _hash_canonical_value(
    val: Any,
    h: Any,
    enqueue_callable: Any,
    seen_containers: set[int],
) -> None:
    """Hash a closure cell / partial arg / default value canonically and queue nested callables."""
    if val is None:
        h.update(b"None;")
        return
    if isinstance(val, bool):
        h.update(b"bool:1;" if val else b"bool:0;")
        return
    if isinstance(val, int):
        h.update(f"int:{val};".encode("utf-8"))
        return
    if isinstance(val, float):
        h.update(b"float:" + struct.pack("!d", val) + b";")
        return
    if isinstance(val, complex):
        h.update(b"complex:" + struct.pack("!dd", val.real, val.imag) + b";")
        return
    if isinstance(val, str):
        raw = val.encode("utf-8")
        h.update(f"str:{len(raw)}:".encode("utf-8") + raw + b";")
        return
    if isinstance(val, (bytes, bytearray)):
        h.update(f"bytes:{len(val)}:".encode("utf-8") + bytes(val) + b";")
        return
    if isinstance(val, types.CodeType):
        _hash_code_object(val, h, enqueue_callable, seen_containers)
        return
    if isinstance(val, types.ModuleType):
        h.update(f"module:{val.__name__};".encode("utf-8"))
        return
    if isinstance(val, pathlib.PurePath):
        raw = val.as_posix().encode("utf-8")
        h.update(f"path:{len(raw)}:".encode("utf-8") + raw + b";")
        return
    if isinstance(val, enum.Enum):
        cls = type(val)
        h.update(f"enum:{cls.__module__}.{cls.__qualname__}.{val.name}=".encode("utf-8"))
        _hash_canonical_value(val.value, h, enqueue_callable, seen_containers)
        return
    if isinstance(val, (tuple, list)):
        vid = id(val)
        tag = b"tuple" if isinstance(val, tuple) else b"list"
        if vid in seen_containers:
            h.update(tag + b":<cycle>;")
            return
        seen_containers.add(vid)
        try:
            h.update(tag + f":{len(val)}[".encode("utf-8"))
            for item in val:
                _hash_canonical_value(item, h, enqueue_callable, seen_containers)
            h.update(b"];")
        finally:
            seen_containers.discard(vid)
        return
    if isinstance(val, (set, frozenset)):
        tag = b"set" if isinstance(val, set) else b"frozenset"
        elem_pairs: list[tuple[bytes, list[Any]]] = []
        for item in val:
            eh = hashlib.sha256()
            nested_fns: list[Any] = []
            _hash_canonical_value(item, eh, nested_fns.append, seen_containers)
            elem_pairs.append((eh.digest(), nested_fns))
        elem_pairs.sort(key=lambda pair: pair[0])
        h.update(tag + f":{len(elem_pairs)}{{".encode("utf-8"))
        for dig, nested_fns in elem_pairs:
            h.update(dig)
            for fn in nested_fns:
                enqueue_callable(fn)
        h.update(b"};")
        return
    if isinstance(val, dict):
        vid = id(val)
        if vid in seen_containers:
            h.update(b"dict:<cycle>;")
            return
        seen_containers.add(vid)
        try:
            items: list[tuple[bytes, list[Any], Any]] = []
            for k, v in val.items():
                kh = hashlib.sha256()
                k_fns: list[Any] = []
                _hash_canonical_value(k, kh, k_fns.append, seen_containers)
                items.append((kh.digest(), k_fns, v))
            items.sort(key=lambda it: it[0])
            h.update(f"dict:{len(items)}{{".encode("utf-8"))
            for kdig, k_fns, v in items:
                h.update(kdig + b"=>")
                for fn in k_fns:
                    enqueue_callable(fn)
                _hash_canonical_value(v, h, enqueue_callable, seen_containers)
            h.update(b"};")
        finally:
            seen_containers.discard(vid)
        return
    if isinstance(val, functools.partial):
        h.update(b"partial_ref;")
        enqueue_callable(val)
        return
    if isinstance(val, type):
        h.update(f"type:{val.__module__}.{val.__qualname__};".encode("utf-8"))
        enqueue_callable(val)
        return
    if callable(val):
        mod = getattr(val, "__module__", "") or ""
        qual = getattr(val, "__qualname__", getattr(val, "__name__", type(val).__qualname__))
        h.update(f"callable:{mod}.{qual};".encode("utf-8"))
        enqueue_callable(val)
        return
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        cls = type(val)
        vid = id(val)
        if vid in seen_containers:
            h.update(f"dc:{cls.__module__}.{cls.__qualname__}:<cycle>;".encode("utf-8"))
            return
        seen_containers.add(vid)
        try:
            h.update(f"dc:{cls.__module__}.{cls.__qualname__}{{".encode("utf-8"))
            for fld in sorted(dataclasses.fields(val), key=lambda f: f.name):
                h.update(f"{fld.name}=".encode("utf-8"))
                _hash_canonical_value(getattr(val, fld.name), h, enqueue_callable, seen_containers)
            h.update(b"};")
        finally:
            seen_containers.discard(vid)
        return
    cls = type(val)
    h.update(f"obj:{cls.__module__}.{cls.__qualname__}:".encode("utf-8"))
    if hasattr(val, "__dict__"):
        _hash_canonical_value(val.__dict__, h, enqueue_callable, seen_containers)
    else:
        raw = repr(val).encode("utf-8")
        h.update(f"{len(raw)}:".encode("utf-8") + raw + b";")


def _spec_manifest_fingerprint(spec: Any, root: pathlib.Path | None = None) -> bytes:
    """Hash ONLY this kernel spec descriptor + its argument factories, closures and referenced helpers.

    Editing an unrelated manifest (e.g. `manifest_attn.py` when hashing a Dense GEMM kernel) or
    an unrelated entry in the same manifest file will NOT alter this fingerprint.
    """
    base_root = ROOT if root is None else root
    h = hashlib.sha256()
    desc = {
        "name": getattr(spec, "name", ""),
        "module": getattr(spec, "module", ""),
        "fn": getattr(spec, "fn", ""),
        "family": getattr(spec, "family", ""),
        "tuning_family": getattr(spec, "tuning_family", None),
        "route_fields": list(getattr(spec, "route_fields", ())),
        "reg_cap": getattr(spec, "reg_cap", 0),
        "workspace_formula": getattr(spec, "workspace_formula", "0"),
    }
    h.update(json.dumps(desc, sort_keys=True).encode("utf-8"))

    mk = getattr(spec, "make_fake_args", None)
    if not callable(mk):
        return h.digest()

    seen_syms: set[tuple[str, str]] = set()
    sym_queue: list[tuple[str, str]] = []
    seen_callables: set[int] = set()
    fn_queue: collections.deque[Any] = collections.deque()
    seen_containers: set[int] = set()

    def _enqueue_callable(obj: Any) -> None:
        oid = id(obj)
        if oid not in seen_callables:
            seen_callables.add(oid)
            fn_queue.append(obj)

    def _drain_sym_queue() -> None:
        while sym_queue:
            cur_mod, cur_sym = sym_queue.pop()
            key = (cur_mod, cur_sym)
            if key in seen_syms:
                continue
            seen_syms.add(key)
            mod_path = _resolve_module_path(cur_mod, base_root) if cur_mod else None
            if mod_path is None:
                continue
            try:
                defs, imports = _load_ast_module_defs(mod_path, base_root)
            except Exception:
                continue
            entry = defs.get(cur_sym)
            if entry is None:
                continue
            dumped, refs = entry
            h.update(f"\n@{cur_mod}.{cur_sym}\n".encode("utf-8"))
            h.update(dumped.encode("utf-8"))
            for ref in refs:
                if ref in defs:
                    sym_queue.append((cur_mod, ref))
                elif ref in imports:
                    sym_queue.append(imports[ref])

    _enqueue_callable(mk)
    adapter = getattr(spec, "tvm_ffi_adapter", None)
    if adapter is not None:
        h.update(b"|tvm_ffi_adapter")
        _enqueue_callable(adapter)
    is_root = True
    while fn_queue:
        fn = fn_queue.popleft()

        if isinstance(fn, functools.partial):
            h.update(b"|fake_args:functools.partial" if is_root else b"\n@partial")
            is_root = False
            h.update(b"\n@partial_args:")
            _hash_canonical_value(fn.args, h, _enqueue_callable, seen_containers)
            h.update(b"\n@partial_keywords:")
            _hash_canonical_value(fn.keywords or {}, h, _enqueue_callable, seen_containers)
            _enqueue_callable(fn.func)
            continue

        if inspect.ismethod(fn):
            h.update(b"|fake_args:bound_method" if is_root else b"\n@bound_method")
            is_root = False
            _hash_canonical_value(fn.__self__, h, _enqueue_callable, seen_containers)
            _enqueue_callable(fn.__func__)
            continue

        if isinstance(fn, type):
            mod_name = getattr(fn, "__module__", "") or ""
            cls_name = getattr(fn, "__name__", "") or ""
            h.update(
                f"|fake_args:{mod_name}.{cls_name}".encode("utf-8")
                if is_root
                else f"\n@type:{mod_name}.{cls_name}".encode("utf-8")
            )
            is_root = False
            sym_queue.append((mod_name, cls_name))
            _drain_sym_queue()
            continue

        if not inspect.isroutine(fn) and not hasattr(fn, "__code__"):
            cls = type(fn)
            h.update(
                f"|fake_args:{cls.__module__}.{cls.__qualname__}".encode("utf-8")
                if is_root
                else f"\n@callable_obj:{cls.__module__}.{cls.__qualname__}".encode("utf-8")
            )
            is_root = False
            if hasattr(fn, "__dict__"):
                _hash_canonical_value(fn.__dict__, h, _enqueue_callable, seen_containers)
            call_fn = getattr(cls, "__call__", None)
            if callable(call_fn):
                _enqueue_callable(call_fn)
            continue

        mod_name = getattr(fn, "__module__", "") or ""
        fn_name = getattr(fn, "__name__", "") or ""
        qual_name = getattr(fn, "__qualname__", fn_name) or fn_name
        if is_root:
            h.update(f"|fake_args:{mod_name}.{fn_name}".encode("utf-8"))
            is_root = False
        else:
            h.update(f"\n@callable:{mod_name}.{qual_name}".encode("utf-8"))

        wrapped = getattr(fn, "__wrapped__", None)
        code_obj = getattr(fn, "__code__", None)
        mod_path = _resolve_module_path(mod_name, base_root) if mod_name else None
        defs: dict[str, tuple[str, tuple[str, ...]]] = {}
        imports: dict[str, tuple[str, str]] = {}
        if mod_path is not None:
            try:
                defs, imports = _load_ast_module_defs(mod_path, base_root)
            except Exception:
                defs, imports = {}, {}

        matched_top_level = False
        if "<locals>" in qual_name:
            outer_sym = qual_name.split(".<locals>.", 1)[0].split(".", 1)[0]
            if outer_sym in defs and wrapped is None:
                h.update(f"|qual:{qual_name}".encode("utf-8"))
                sym_queue.append((mod_name, outer_sym))
                _drain_sym_queue()
                if code_obj is not None:
                    h.update(b"\n@inner_code\n")
                    _hash_code_object(code_obj, h, _enqueue_callable, seen_containers)
                matched_top_level = True
            elif fn_name in defs and wrapped is None:
                sym_queue.append((mod_name, fn_name))
                _drain_sym_queue()
                matched_top_level = True
        elif fn_name in defs and wrapped is None:
            sym_queue.append((mod_name, fn_name))
            _drain_sym_queue()
            matched_top_level = True
        elif "." in qual_name and wrapped is None:
            top_sym = qual_name.split(".", 1)[0]
            if top_sym in defs:
                h.update(f"|qual:{qual_name}".encode("utf-8"))
                sym_queue.append((mod_name, top_sym))
                _drain_sym_queue()
                if code_obj is not None:
                    h.update(b"\n@member_code\n")
                    _hash_code_object(code_obj, h, _enqueue_callable, seen_containers)
                matched_top_level = True

        if not matched_top_level:
            if qual_name != fn_name:
                h.update(f"|qual:{qual_name}".encode("utf-8"))
            try:
                src = textwrap.dedent(inspect.getsource(fn))
                h.update(b"\n@inspect_src\n" + src.encode("utf-8"))
            except Exception:
                pass
            if code_obj is not None:
                h.update(b"\n@code_obj\n")
                _hash_code_object(code_obj, h, _enqueue_callable, seen_containers)
                if defs or imports:
                    for ref in sorted(set(code_obj.co_names)):
                        if ref in defs:
                            sym_queue.append((mod_name, ref))
                        elif ref in imports:
                            sym_queue.append(imports[ref])
                    _drain_sym_queue()

        closure = getattr(fn, "__closure__", None)
        if closure:
            freevars = code_obj.co_freevars if code_obj is not None else ()
            h.update(b"\n@closure:")
            for idx, cell in enumerate(closure):
                cname = freevars[idx] if idx < len(freevars) else f"cell_{idx}"
                h.update(f"{cname}=".encode("utf-8"))
                try:
                    cval = cell.cell_contents
                except ValueError:
                    h.update(b"<empty_cell>;")
                else:
                    _hash_canonical_value(cval, h, _enqueue_callable, seen_containers)

        defaults = getattr(fn, "__defaults__", None)
        if defaults is not None:
            h.update(b"\n@defaults:")
            _hash_canonical_value(defaults, h, _enqueue_callable, seen_containers)
        kwdefaults = getattr(fn, "__kwdefaults__", None)
        if kwdefaults is not None:
            h.update(b"\n@kwdefaults:")
            _hash_canonical_value(kwdefaults, h, _enqueue_callable, seen_containers)

        if callable(wrapped):
            h.update(b"\n@wrapped")
            _enqueue_callable(wrapped)

    return h.digest()


def _source_hash(
    arch: str,
    spec_name: str,
    module_name: str,
    extra_files: list[pathlib.Path] | tuple[pathlib.Path, ...] = (),
    *,
    spec: Any | None = None,
    compile_opts: str | None = None,
    dsl_ver: str | None = None,
    ptxas_ver: str | None = None,
    root: pathlib.Path | None = None,
) -> str:
    """Compute per-kernel content hash over actual kernel dependencies, spec, and toolchain."""
    base_root = ROOT if root is None else root
    opts = _compile_options(arch) if compile_opts is None else compile_opts
    dsl = _dsl_version_fast() if dsl_ver is None else dsl_ver
    ptx = _ptxas_version_fast() if ptxas_ver is None else ptxas_ver

    h = hashlib.sha256()
    h.update(f"arch={arch}|name={spec_name}|mod={module_name}|opts={opts}|dsl={dsl}|ptxas={ptx}".encode("utf-8"))

    if spec is not None:
        h.update(b"|spec=")
        h.update(_spec_manifest_fingerprint(spec, root=base_root))

    dep_files = set(_kernel_dependency_files(module_name, root=base_root))
    for ef in extra_files:
        p = pathlib.Path(ef)
        if p.is_file():
            dep_files.add(p)

    for p in sorted(dep_files):
        rel = str(p.relative_to(base_root)) if p.is_relative_to(base_root) else str(p)
        h.update(b"\0FILE:" + rel.encode("utf-8") + b"\0")
        h.update(p.read_bytes())

    return h.hexdigest()[:24]


def _compute_cache_tag(
    arch: str,
    spec: Any,
    dsl_ver: str,
    *,
    ptxas_ver: str | None = None,
    compile_opts: str | None = None,
    root: pathlib.Path | None = None,
) -> str:
    digest = _source_hash(
        arch,
        spec.name,
        spec.module,
        (),
        spec=spec,
        compile_opts=compile_opts,
        dsl_ver=dsl_ver,
        ptxas_ver=ptxas_ver,
        root=root,
    )
    return f"{digest}:dsl={dsl_ver}:iso={CACHE_ISO_VERSION}"


def _write_cache_sentinel(
    hash_path: pathlib.Path, cache_tag: str, obj_sha256: str, cubin_sha256: str
) -> None:
    payload = {
        "schema_version": 2,
        "cache_tag": cache_tag,
        "obj_sha256": obj_sha256,
        "cubin_sha256": cubin_sha256,
    }
    _atomic_write_text(hash_path, json.dumps(payload, sort_keys=True) + "\n")


def _read_cache_sentinel(hash_path: pathlib.Path) -> dict[str, str] | None:
    if not hash_path.is_file():
        return None
    try:
        data = json.loads(hash_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema_version") != 2:
        return None
    tag = data.get("cache_tag")
    obj_sha = data.get("obj_sha256")
    cubin_sha = data.get("cubin_sha256")
    if not (isinstance(tag, str) and isinstance(obj_sha, str) and isinstance(cubin_sha, str)):
        return None
    return {"cache_tag": tag, "obj_sha256": obj_sha, "cubin_sha256": cubin_sha}


def _check_cached_kernel(
    build_dir: pathlib.Path,
    arch: str,
    spec: Any,
    dsl_ver: str,
    *,
    ptxas_ver: str | None = None,
    compile_opts: str | None = None,
    root: pathlib.Path | None = None,
) -> dict[str, Any] | None:
    """Pure-Python cache check executed BEFORE spawning any `cutlass` worker."""
    obj_path = build_dir / f"{spec.name}.o"
    cubin_path = build_dir / f"{spec.name}.cubin"
    hash_path = build_dir / f"{spec.name}.sha256"
    if not (obj_path.is_file() and cubin_path.is_file() and hash_path.is_file()):
        return None
    sentinel = _read_cache_sentinel(hash_path)
    if sentinel is None:
        return None
    expected = _compute_cache_tag(
        arch, spec, dsl_ver, ptxas_ver=ptxas_ver, compile_opts=compile_opts, root=root
    )
    if sentinel["cache_tag"] != expected:
        return None
    actual_obj_sha = _file_sha256(obj_path)
    actual_cubin_sha = _file_sha256(cubin_path)
    if actual_obj_sha != sentinel["obj_sha256"] or actual_cubin_sha != sentinel["cubin_sha256"]:
        return None
    return {
        "name": spec.name,
        "cached": True,
        "elapsed_s": 0.0,
        "obj": str(obj_path),
        "cubin": str(cubin_path),
        "hash": expected,
        "obj_sha256": actual_obj_sha,
        "cubin_sha256": actual_cubin_sha,
    }


def _compile_one_worker(args_tuple: tuple[str, str, str, bool]) -> dict[str, Any]:
    """Subprocess worker: compile a single kernel on CPU with full dump/cache isolation."""
    arch, spec_name, out_dir_str, force = args_tuple
    out_dir = pathlib.Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / ".work" / spec_name
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    cache_dir = work_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # CRITICAL: set ALL CuTe-DSL env vars and chdir BEFORE importing cutlass!
    # CUTLASS 4.8.x caches Path.cwd() via @lru_cache in get_default_file_dump_root();
    # running inside a fresh spawn worker (max_tasks_per_child=1) guarantees zero
    # cross-kernel .cubin/.ptx or in-process cache collisions.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUTE_DSL_ARCH"] = arch
    os.environ["CUTE_DSL_NO_CACHE"] = "1"
    os.environ["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"
    os.environ["CUTE_DSL_DUMP_DIR"] = str(work_dir)
    os.environ["CUTE_DSL_CACHE_DIR"] = str(cache_dir)
    prev_cwd = os.getcwd()
    os.chdir(work_dir)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    try:
        pool = _load_arch_kernels(arch)
        spec = next(k for k in pool if k.name == spec_name)

        obj_path = out_dir / f"{spec.name}.o"
        cubin_path = out_dir / f"{spec.name}.cubin"
        ptx_path = out_dir / f"{spec.name}.ptx"
        hash_path = out_dir / f"{spec.name}.sha256"

        dsl_ver = _dsl_version_fast()
        ptxas_ver = _ptxas_version_fast()
        opts = _compile_options(arch)
        if not force:
            hit = _check_cached_kernel(
                out_dir, arch, spec, dsl_ver, ptxas_ver=ptxas_ver, compile_opts=opts
            )
            if hit is not None:
                return hit

        import cutlass
        import cutlass.cute as cute

        src_hash = _compute_cache_tag(
            arch, spec, str(cutlass.__version__), ptxas_ver=ptxas_ver, compile_opts=opts
        )
        # Invalidate hash sentinel BEFORE rewriting artifacts so interrupted builds never corrupt cache.
        hash_path.unlink(missing_ok=True)

        t0 = time.perf_counter()
        mod = importlib.import_module(spec.module)
        fn = getattr(mod, spec.fn)
        # Ensure unique entry symbol/dump basename even for closure factories.
        if hasattr(fn, "_func") and getattr(fn._func, "__name__", None) == "entry":
            fn._func.__name__ = spec.name
            fn._func.__qualname__ = spec.name
        elif getattr(fn, "__name__", None) == "entry":
            fn.__name__ = spec.name
            fn.__qualname__ = spec.name
        fake_args = spec.make_fake_args(cute, cutlass)
        if spec.tvm_ffi_adapter is not None:
            fake_args = spec.tvm_ffi_adapter(cute, cutlass, fake_args)
        compiled = cute.compile(fn, *fake_args, options=opts)

        fd_obj, tmp_obj_str = tempfile.mkstemp(dir=str(out_dir), prefix=f".{spec.name}.", suffix=".o.tmp")
        os.close(fd_obj)
        tmp_obj = pathlib.Path(tmp_obj_str)
        try:
            compiled.export_to_c(str(tmp_obj), function_name=spec.name, enable_pic=True)
            os.chmod(tmp_obj, 0o644)
            os.replace(tmp_obj, obj_path)
        except BaseException:
            tmp_obj.unlink(missing_ok=True)
            raise

        cubin_bytes = getattr(compiled, "__cubin__", None)
        if cubin_bytes is None:
            raise RuntimeError(f"Kernel {spec.name} did not expose __cubin__ after --keep-cubin")
        if isinstance(cubin_bytes, (str, pathlib.Path)):
            cubin_bytes = pathlib.Path(cubin_bytes).read_bytes()
        _atomic_write_bytes(cubin_path, cubin_bytes)

        ptx_text = getattr(compiled, "__ptx__", None)
        if ptx_text is not None:
            if isinstance(ptx_text, bytes):
                _atomic_write_bytes(ptx_path, ptx_text)
            else:
                _atomic_write_text(ptx_path, str(ptx_text))

        obj_sha = _file_sha256(obj_path)
        cubin_sha = _file_sha256(cubin_path)
        _write_cache_sentinel(hash_path, src_hash, obj_sha, cubin_sha)
        elapsed = time.perf_counter() - t0
        return {
            "name": spec.name,
            "cached": False,
            "elapsed_s": round(elapsed, 3),
            "obj": str(obj_path),
            "cubin": str(cubin_path),
            "hash": src_hash,
            "obj_sha256": obj_sha,
            "cubin_sha256": cubin_sha,
        }
    except Exception as exc:
        raise RuntimeError(f"Failed compiling {spec_name}: {exc}\n{traceback.format_exc()}") from None
    finally:
        os.chdir(prev_cwd)
        shutil.rmtree(work_dir, ignore_errors=True)


def _compute_linker_flags(lib_dir: pathlib.Path, link_libs: list[str]) -> list[str]:
    rpaths = ["-Wl,-rpath,$ORIGIN"]
    seen_dirs = {str(lib_dir)}
    for lib_str in link_libs:
        d = str(pathlib.Path(lib_str).parent)
        if d not in seen_dirs:
            rpaths.append(f"-Wl,-rpath,{d}")
            seen_dirs.add(d)
    return ["gcc", "-shared"] + rpaths


def _compute_link_key(
    arch: str,
    link_specs: list[Any],
    by_name: dict[str, dict[str, Any]],
    linker_flags: list[str],
    runtime_lib_hashes: dict[str, str],
) -> str:
    """Compute a content SHA-256 link key over ALL input .o/.cubin bytes + linker flags."""
    h = hashlib.sha256()
    header = {
        "arch": arch,
        "linker_flags": list(linker_flags),
        "runtime_lib_hashes": dict(sorted(runtime_lib_hashes.items())),
    }
    h.update(json.dumps(header, sort_keys=True).encode("utf-8"))
    for s in sorted(link_specs, key=lambda item: item.name):
        rec = by_name[s.name]
        obj_p = pathlib.Path(rec["obj"])
        cubin_p = pathlib.Path(rec["cubin"])
        obj_sha = rec.get("obj_sha256") or _file_sha256(obj_p)
        cubin_sha = rec.get("cubin_sha256") or _file_sha256(cubin_p)
        rec["obj_sha256"] = obj_sha
        rec["cubin_sha256"] = cubin_sha
        entry = f"\n{s.name}|{rec['hash']}|{obj_sha}|{cubin_sha}"
        h.update(entry.encode("utf-8"))
    return h.hexdigest()


def _compute_bundle_seal(
    arch: str,
    so_file: str,
    so_sha256: str,
    tuned_file: str,
    tuned_sha256: str,
    link_key: str,
    *,
    bundle_version: int = BUNDLE_VERSION,
) -> str:
    payload = (
        f"v{bundle_version}|{arch}|{so_file}|{so_sha256}|"
        f"{tuned_file}|{tuned_sha256}|{link_key}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_bundle_seal(
    lib_dir: pathlib.Path,
    arch: str,
    *,
    meta_path: pathlib.Path | None = None,
    tuned_path: pathlib.Path | None = None,
) -> tuple[bool, str]:
    """Verify atomic bundle integrity across kernels_meta*.json, .so, and tuned_*.json."""
    cfg = _ARCH_CONFIGS.get(arch)
    if cfg is None:
        return False, f"unknown arch {arch!r}"
    mp = meta_path if meta_path is not None else (lib_dir / cfg["meta_name"])
    if not mp.is_file():
        return False, f"missing metadata file {mp}"
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"unreadable metadata {mp}: {exc}"

    if meta.get("arch") != arch:
        return False, f"{mp.name}: arch mismatch ({meta.get('arch')!r} != {arch!r})"
    bver = meta.get("bundle_version")
    seal = meta.get("bundle_seal")
    so_file = meta.get("so_file")
    so_sha_exp = meta.get("so_sha256")
    tuned_file = meta.get("tuned_file")
    tuned_sha_exp = meta.get("tuned_sha256")
    link_key = meta.get("link_key")
    if not all(
        (
            bver == BUNDLE_VERSION,
            isinstance(seal, str) and len(seal) == 64,
            isinstance(so_file, str) and so_file,
            isinstance(so_sha_exp, str) and len(so_sha_exp) == 64,
            isinstance(tuned_file, str) and tuned_file,
            isinstance(tuned_sha_exp, str) and len(tuned_sha_exp) == 64,
            isinstance(link_key, str) and len(link_key) == 64,
        )
    ):
        return False, f"{mp.name}: incomplete or missing bundle seal fields"

    so_p = lib_dir / so_file
    if not so_p.is_file():
        return False, f"{mp.name}: missing shared library {so_p}"
    so_sha_act = _file_sha256(so_p)
    if so_sha_act != so_sha_exp:
        return False, (
            f"{mp.name}: .so SHA-256 mismatch for {so_file} "
            f"(expected {so_sha_exp[:12]}, actual {so_sha_act[:12]})"
        )

    tp = tuned_path if tuned_path is not None else (lib_dir / tuned_file)
    if not tp.is_file():
        return False, f"{mp.name}: missing tuned file {tp}"
    tuned_sha_act = _file_sha256(tp)
    if tuned_sha_act != tuned_sha_exp:
        return False, (
            f"{mp.name}: tuned JSON SHA-256 mismatch for {tp.name} "
            f"(expected {tuned_sha_exp[:12]}, actual {tuned_sha_act[:12]})"
        )

    recomputed = _compute_bundle_seal(
        arch, so_file, so_sha_act, tuned_file, tuned_sha_act, link_key, bundle_version=bver
    )
    if recomputed != seal:
        return False, (
            f"{mp.name}: bundle_seal mismatch "
            f"(expected {seal[:12]}, recomputed {recomputed[:12]})"
        )
    return True, f"{mp.name}: bundle seal verified ({seal[:12]})"


def _run_link(
    arch: str,
    obj_paths: list[str],
    so_path: pathlib.Path,
    lib_dir: pathlib.Path,
    *,
    stage_only: bool = False,
) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUTE_DSL_ARCH"] = arch
    os.environ["CUTE_DSL_NO_CACHE"] = "1"
    import cutlass
    import cutlass.cute as cute

    runtime_libs = cute.runtime.find_runtime_libraries(enable_tvm_ffi=True)
    bundled: list[str] = []
    link_libs: list[str] = []
    runtime_lib_hashes: dict[str, str] = {}
    lib_dir.mkdir(parents=True, exist_ok=True)
    for lib_str in runtime_libs:
        p = pathlib.Path(lib_str)
        if p.name.startswith("libcute_dsl_runtime"):
            dst = lib_dir / p.name
            if not dst.exists() or dst.stat().st_size != p.stat().st_size:
                _atomic_copy_file(p, dst)
            bundled.append(dst.name)
            link_libs.append(str(dst))
            runtime_lib_hashes[dst.name] = _file_sha256(dst)
        else:
            link_libs.append(str(p))
            if p.is_file():
                runtime_lib_hashes[p.name] = _file_sha256(p)

    linker_flags = _compute_linker_flags(lib_dir, link_libs)
    rpaths = linker_flags[2:]

    fd_so, tmp_so_str = tempfile.mkstemp(dir=str(so_path.parent), prefix=f".{so_path.name}.", suffix=".tmp")
    os.close(fd_so)
    tmp_so = pathlib.Path(tmp_so_str)
    try:
        cmd = ["gcc", "-shared", "-o", str(tmp_so)] + obj_paths + link_libs + rpaths
        subprocess.run(cmd, check=True)
        os.chmod(tmp_so, 0o755)
        with tmp_so.open("rb") as fh:
            os.fsync(fh.fileno())
        so_bytes = tmp_so.stat().st_size
        so_sha256 = _file_sha256(tmp_so)
        if not stage_only:
            os.replace(tmp_so, so_path)
            staged_so = None
        else:
            staged_so = tmp_so
    except BaseException:
        tmp_so.unlink(missing_ok=True)
        raise
    return {
        "so_path": str(so_path),
        "staged_so": staged_so,
        "so_bytes": so_bytes,
        "so_sha256": so_sha256,
        "bundled_libs": bundled,
        "linker_flags": linker_flags,
        "runtime_lib_hashes": runtime_lib_hashes,
        "cutlass_dsl_version": str(cutlass.__version__),
    }


def _validate_link_objects(
    arch: str,
    link_specs: list[Any],
    by_name: dict[str, dict[str, Any]],
    build_dir: pathlib.Path,
    dsl_ver: str,
    *,
    ptxas_ver: str | None = None,
    compile_opts: str | None = None,
    root: pathlib.Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Enforce full cache-tag & content SHA-256 validation for EVERY object entering a link.

    Refuses to link any missing, untagged, stale, or corrupted .o/.cubin object.
    """
    validated: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for s in link_specs:
        hit = _check_cached_kernel(
            build_dir,
            arch,
            s,
            dsl_ver,
            ptxas_ver=ptxas_ver,
            compile_opts=compile_opts,
            root=root,
        )
        if hit is None:
            obj_p = build_dir / f"{s.name}.o"
            hash_p = build_dir / f"{s.name}.sha256"
            if not obj_p.is_file():
                reason = "missing .o"
            elif not hash_p.is_file():
                reason = "missing .sha256 cache tag (untagged object)"
            else:
                reason = "stale or corrupted cache tag / artifact hash"
            errors.append(f"{s.name}: {reason}")
            continue
        rec = dict(by_name.get(s.name, hit))
        rec["obj"] = hit["obj"]
        rec["cubin"] = hit["cubin"]
        rec["hash"] = hit["hash"]
        rec["obj_sha256"] = hit["obj_sha256"]
        rec["cubin_sha256"] = hit["cubin_sha256"]
        validated[s.name] = rec
    if errors:
        raise RuntimeError(
            f"[aot_build] Refusing {arch} link due to invalid/stale/untagged objects "
            f"({len(errors)}): " + "; ".join(errors[:10])
        )
    return validated


def _resolve_link_targets(
    arch: str,
    cfg: dict[str, Any],
    all_specs: list[Any],
    target_specs: list[Any],
    compiled_results: list[dict[str, Any]],
    build_dir: pathlib.Path,
    family: str | None,
    *,
    lib_dir: pathlib.Path | None = None,
    dsl_ver: str | None = None,
    ptxas_ver: str | None = None,
    compile_opts: str | None = None,
    validate_cache: bool = False,
    root: pathlib.Path | None = None,
) -> tuple[list[Any], dict[str, dict[str, Any]], pathlib.Path, pathlib.Path]:
    """Resolve canonical full-arch vs isolated `--family` link targets.

    When `family` is passed, ALWAYS writes isolated `<so_stem>_<family>.so` and
    `<meta_stem>_<family>.json` containing only `target_specs`, NEVER linking stale
    sibling `.o` objects into or clobbering canonical `libfso_kernels_<arch>.so`.
    """
    out_lib_dir = LIB_DIR if lib_dir is None else lib_dir
    by_name = {r["name"]: dict(r) for r in compiled_results}

    if family is not None:
        so_stem = pathlib.Path(cfg["so_name"]).stem
        meta_stem = pathlib.Path(cfg["meta_name"]).stem
        fam_so = out_lib_dir / f"{so_stem}_{family}.so"
        fam_meta = out_lib_dir / f"{meta_stem}_{family}.json"
        print(
            f"[aot_build] Isolated --family={family!r} build ({len(target_specs)} kernel(s)): "
            f"writing {fam_so.name} + {fam_meta.name} without touching canonical {cfg['so_name']}",
            flush=True,
        )
        fam_by_name = {s.name: by_name[s.name] for s in target_specs}
        if validate_cache:
            dv = _dsl_version_fast() if dsl_ver is None else dsl_ver
            fam_by_name = _validate_link_objects(
                arch,
                target_specs,
                fam_by_name,
                build_dir,
                dv,
                ptxas_ver=ptxas_ver,
                compile_opts=compile_opts,
                root=root,
            )
        return target_specs, fam_by_name, fam_so, fam_meta

    missing = [s.name for s in all_specs if s.name not in by_name]
    if missing:
        raise RuntimeError(
            f"[aot_build] Canonical {arch} link missing {len(missing)} compiled kernel(s): {missing[:10]}"
        )
    if validate_cache:
        dv = _dsl_version_fast() if dsl_ver is None else dsl_ver
        by_name = _validate_link_objects(
            arch,
            all_specs,
            by_name,
            build_dir,
            dv,
            ptxas_ver=ptxas_ver,
            compile_opts=compile_opts,
            root=root,
        )
    return all_specs, by_name, out_lib_dir / cfg["so_name"], out_lib_dir / cfg["meta_name"]


def _cached_runtime_link_context(
    lib_dir: pathlib.Path, prev_meta: dict[str, Any] | None
) -> tuple[list[str], dict[str, str], list[str]] | None:
    """Resolve bundled runtime library hashes & linker flags without importing cutlass."""
    if prev_meta is None:
        return None
    bundled = list(prev_meta.get("bundled_libs", []))
    prev_flags = prev_meta.get("linker_flags")
    prev_rt_hashes = prev_meta.get("runtime_lib_hashes")
    if not bundled or not isinstance(prev_flags, list) or not isinstance(prev_rt_hashes, dict):
        return None
    cur_hashes: dict[str, str] = {}
    for bname in bundled:
        bp = lib_dir / bname
        if not bp.is_file():
            return None
        cur_hashes[bname] = _file_sha256(bp)
    # Any non-bundled runtime libs recorded in prev_meta must keep matching flags; if only
    # bundled libs were recorded, cur_hashes matches prev_rt_hashes exactly.
    for lib_name, old_sha in prev_rt_hashes.items():
        if lib_name not in cur_hashes:
            cur_hashes[lib_name] = str(old_sha)
    return [str(f) for f in prev_flags], cur_hashes, bundled


def build_all(arch: str = ARCH, jobs: int = 8, force: bool = False, family: str | None = None) -> int:
    if arch not in _ARCH_CONFIGS:
        print(f"Unsupported arch={arch!r}; expected one of {sorted(_ARCH_CONFIGS)}")
        return 1
    cfg = _ARCH_CONFIGS[arch]
    t_total = time.perf_counter()
    write_activation_contract_h(HEADER_PATH)

    all_specs = _load_arch_kernels(arch)
    specs = [s for s in all_specs if family is None or s.family == family]
    if not specs:
        print(f"No kernels matched arch={arch!r} family={family!r}")
        return 1

    build_dir = ROOT / "build_artifacts" / arch
    build_dir.mkdir(parents=True, exist_ok=True)
    LIB_DIR.mkdir(parents=True, exist_ok=True)

    os.environ["CUTE_DSL_NO_CACHE"] = "1"
    dsl_ver = _dsl_version_fast()
    ptxas_ver = _ptxas_version_fast()
    compile_opts = _compile_options(arch)
    results: list[dict[str, Any]] = []
    uncached_specs: list[Any] = []
    if force:
        uncached_specs = list(specs)
    else:
        for s in specs:
            hit = _check_cached_kernel(
                build_dir, arch, s, dsl_ver, ptxas_ver=ptxas_ver, compile_opts=compile_opts
            )
            if hit is not None:
                results.append(hit)
                print(f"  {s.name:44s} [CACHED]", flush=True)
            else:
                uncached_specs.append(s)

    if uncached_specs:
        work = [(arch, s.name, str(build_dir), force) for s in uncached_specs]
        n_workers = min(max(1, jobs), len(work))
        print(
            f"[aot_build] Compiling {len(work)} {arch} kernel(s) ({len(results)} cached) "
            f"with {n_workers} isolated spawn worker(s) (CPU-only)..."
        )
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers, mp_context=ctx, max_tasks_per_child=1
        ) as pool:
            futs = {pool.submit(_compile_one_worker, item): item[1] for item in work}
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                results.append(r)
                tag = "CACHED" if r["cached"] else f"{r['elapsed_s']:.2f}s"
                print(f"  {r['name']:44s} [{tag}]", flush=True)
    else:
        print(f"[aot_build] All {len(results)} {arch} kernel(s) hit cache (zero cutlass import)!", flush=True)

    shutil.rmtree(build_dir / ".work", ignore_errors=True)
    link_specs, by_name, so_path, meta_path = _resolve_link_targets(
        arch,
        cfg,
        all_specs,
        specs,
        results,
        build_dir,
        family,
        dsl_ver=dsl_ver,
        ptxas_ver=ptxas_ver,
        compile_opts=compile_opts,
        validate_cache=True,
    )

    tuned_src = cfg["tuned_src"]
    tuned_dst_name = cfg["tuned_dst"]
    tuned_dst_path = LIB_DIR / tuned_dst_name
    tuned_sha256 = _file_sha256(tuned_src)

    prev_meta: dict[str, Any] | None = None
    if meta_path.is_file():
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            prev_meta = None

    need_relink = bool(uncached_specs) or force or not so_path.is_file() or prev_meta is None
    link_key = ""
    linker_flags: list[str] = []
    runtime_lib_hashes: dict[str, str] = {}
    if not need_relink:
        rt_ctx = _cached_runtime_link_context(LIB_DIR, prev_meta)
        if rt_ctx is None:
            need_relink = True
        else:
            linker_flags, runtime_lib_hashes, _ = rt_ctx
            link_key = _compute_link_key(arch, link_specs, by_name, linker_flags, runtime_lib_hashes)
            so_sha_actual = _file_sha256(so_path)
            if (
                prev_meta.get("arch") != arch
                or prev_meta.get("so_file") != so_path.name
                or prev_meta.get("link_key") != link_key
                or prev_meta.get("so_sha256") != so_sha_actual
                or set(prev_meta.get("kernels", {}).keys()) != {s.name for s in link_specs}
            ):
                need_relink = True

    staged_files: list[tuple[pathlib.Path, pathlib.Path]] = []
    try:
        if need_relink:
            obj_paths = [by_name[s.name]["obj"] for s in sorted(link_specs, key=lambda s: s.name)]
            link_info = _run_link(arch, obj_paths, so_path, LIB_DIR, stage_only=True)
            linker_flags = link_info["linker_flags"]
            runtime_lib_hashes = link_info["runtime_lib_hashes"]
            link_key = _compute_link_key(arch, link_specs, by_name, linker_flags, runtime_lib_hashes)
            staged_files.append((link_info["staged_so"], so_path))
        else:
            assert prev_meta is not None
            link_info = {
                "so_path": str(so_path),
                "so_bytes": so_path.stat().st_size,
                "so_sha256": _file_sha256(so_path),
                "bundled_libs": list(prev_meta.get("bundled_libs", ["libcute_dsl_runtime.so"])),
                "linker_flags": linker_flags,
                "runtime_lib_hashes": runtime_lib_hashes,
                "cutlass_dsl_version": dsl_ver,
            }

        # Stage tuned JSON + license notices for canonical full-arch builds (never clobber on --family)
        if family is None:
            staged_files.append((_stage_copy_file(tuned_src, tuned_dst_path), tuned_dst_path))
            root_license = ROOT / "LICENSE"
            if root_license.exists():
                staged_files.append((_stage_copy_file(root_license, LIB_DIR / "LICENSE.txt"), LIB_DIR / "LICENSE.txt"))
            vendor_bsd_license = ROOT / "kernels" / "sm100" / "_vendor" / "flashinfer_sm100_blockscaled" / "LICENSE"
            if vendor_bsd_license.exists():
                staged_files.append(
                    (
                        _stage_copy_file(vendor_bsd_license, LIB_DIR / "THIRD_PARTY_LICENSE_NVIDIA_BSD3.txt"),
                        LIB_DIR / "THIRD_PARTY_LICENSE_NVIDIA_BSD3.txt",
                    )
                )

        bundle_seal = _compute_bundle_seal(
            arch,
            so_path.name,
            link_info["so_sha256"],
            tuned_dst_name,
            tuned_sha256,
            link_key,
        )

        meta = {
            "schema_version": 1,
            "bundle_version": BUNDLE_VERSION,
            "bundle_seal": bundle_seal,
            "arch": arch,
            "family_filter": family,
            "so_file": so_path.name,
            "so_bytes": link_info["so_bytes"],
            "so_sha256": link_info["so_sha256"],
            "tuned_file": tuned_dst_name,
            "tuned_sha256": tuned_sha256,
            "link_key": link_key,
            "linker_flags": linker_flags,
            "runtime_lib_hashes": runtime_lib_hashes,
            "compile_options": compile_opts,
            "ptxas_version": ptxas_ver,
            "bundled_libs": link_info["bundled_libs"],
            "cutlass_dsl_version": link_info["cutlass_dsl_version"],
            "kernels": {
                s.name: {
                    "module": s.module,
                    "fn": s.fn,
                    "family": s.family,
                    "tuning_family": s.tuning_family,
                    "route_fields": list(s.route_fields),
                    "reg_cap": s.reg_cap,
                    "workspace_formula": s.workspace_formula,
                    "obj": str(pathlib.Path(by_name[s.name]["obj"]).relative_to(ROOT)),
                    "cubin": str(pathlib.Path(by_name[s.name]["cubin"]).relative_to(ROOT)),
                    "hash": by_name[s.name]["hash"],
                    "obj_sha256": by_name[s.name]["obj_sha256"],
                    "cubin_sha256": by_name[s.name]["cubin_sha256"],
                }
                for s in link_specs
            },
        }
        staged_meta = _stage_bytes(meta_path, (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        staged_files.append((staged_meta, meta_path))

        # Commit staged artifacts together (.so + tuned JSON + sealed metadata last).
        for tmp_p, dst_p in staged_files:
            os.replace(tmp_p, dst_p)
    except BaseException:
        for tmp_p, _ in staged_files:
            tmp_p.unlink(missing_ok=True)
        raise

    if family is None:
        seal_ok, seal_msg = verify_bundle_seal(LIB_DIR, arch, meta_path=meta_path, tuned_path=tuned_dst_path)
        if not seal_ok:
            raise RuntimeError(f"[aot_build] Post-publish bundle seal verification failed: {seal_msg}")

    elapsed_total = time.perf_counter() - t_total
    print(
        f"[aot_build] Linked {so_path.relative_to(ROOT)} "
        f"({link_info['so_bytes'] / 1024:.1f} KiB, {len(link_specs)} kernels, seal={bundle_seal[:12]}) "
        f"in {elapsed_total:.2f}s"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(_ARCH_CONFIGS), default=ARCH)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--family", type=str, default=None)
    args = ap.parse_args()
    return build_all(arch=args.arch, jobs=args.jobs, force=args.force, family=args.family)


if __name__ == "__main__":
    raise SystemExit(main())
