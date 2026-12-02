#!/usr/bin/env python3
"""Minimal pure-Python runner for frozen 0.3.0 pytest-style tests when pytest is absent."""
from __future__ import annotations

import contextlib
import importlib.util
import itertools
import pathlib
import re
import sys
import types


class _Skip(Exception):
    pass


def _install_pytest_shim() -> None:
    if "pytest" in sys.modules:
        return
    try:
        import pytest  # noqa: F401
        return
    except ImportError:
        pass

    mod = types.ModuleType("pytest")

    def _skip(msg: str = ""):
        raise _Skip(msg)

    @contextlib.contextmanager
    def _raises(exc_type, match=None):
        try:
            yield
        except exc_type as exc:
            if match is not None and not re.search(match, str(exc)):
                raise AssertionError(f"Regex {match!r} did not match {str(exc)!r}") from exc
            return
        raise AssertionError(f"DID NOT RAISE {exc_type}")

    class _Mark:
        @staticmethod
        def skipif(cond, reason=""):
            def deco(fn):
                if cond:
                    fn._skip_reason = reason or "skipif"
                return fn
            return deco

        @staticmethod
        def parametrize(argnames, argvalues):
            names = [s.strip() for s in argnames.split(",")] if isinstance(argnames, str) else list(argnames)
            vals = list(argvalues)

            def deco(fn):
                params = list(getattr(fn, "_params", []))
                params.append((names, vals))
                fn._params = params
                return fn
            return deco

    mod.skip = _skip
    mod.raises = _raises
    mod.mark = _Mark()
    sys.modules["pytest"] = mod


def run_file(path: pathlib.Path) -> tuple[int, int, int]:
    _install_pytest_shim()
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    passed = skipped = failed = 0
    for name in sorted(dir(m)):
        if not name.startswith("test_"):
            continue
        fn = getattr(m, name)
        if not callable(fn):
            continue
        if getattr(fn, "_skip_reason", None):
            skipped += 1
            continue
        param_groups = list(reversed(getattr(fn, "_params", [])))
        if not param_groups:
            combos = [{}]
        else:
            all_lists = []
            for names, vals in param_groups:
                if len(names) == 1:
                    all_lists.append([{names[0]: v} for v in vals])
                else:
                    all_lists.append([dict(zip(names, v)) for v in vals])
            combos = []
            for tup in itertools.product(*all_lists):
                d = {}
                for part in tup:
                    d.update(part)
                combos.append(d)
        for kw in combos:
            label = f"{path.name}::{name}({', '.join(f'{k}={v}' for k, v in kw.items())})"
            try:
                fn(**kw)
                print(f"  PASS  {label}")
                passed += 1
            except _Skip as s:
                print(f"  SKIP  {label}: {s}")
                skipped += 1
            except Exception as e:
                print(f"  FAIL  {label}: {type(e).__name__}: {e}")
                failed += 1
    return passed, skipped, failed


def main(argv: list[str]) -> int:
    total_p = total_s = total_f = 0
    for arg in argv:
        p = pathlib.Path(arg)
        files = sorted(p.glob("test_*.py")) if p.is_dir() else [p]
        for f in files:
            print(f"=== {f} ===")
            tp, ts, tf = run_file(f)
            total_p += tp
            total_s += ts
            total_f += tf
    print(f"\nSUMMARY: {total_p} passed, {total_s} skipped, {total_f} failed")
    return 0 if total_f == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
