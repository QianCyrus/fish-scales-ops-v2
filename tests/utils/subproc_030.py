"""Isolated subprocess bridge and persistent worker session for fish-scales-ops 0.3.0 parity.

Solves the same-package-name (``fish_scales_ops`` / ``torch.ops.fish_scales_ops``)
import collision by spawning child Python processes with ``PYTHONPATH=<fso_030_path>``
and strictly verifying ``os.path.realpath(fso.__file__)`` resides inside
``fso_030_path``.
"""
from __future__ import annotations

import inspect
import json
import os
import select
import subprocess
import sys
import tempfile
import textwrap
from typing import Any, Callable

import torch

from .check import assert_bit_exact, assert_close

_V2_PYTHON_DIR = os.path.realpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python")
)

_DEFAULT_030_CANDIDATES = (
    "~/fso-030-kit/python",
    "~/fish-scales-ops/python",
)


def resolve_fso_030_path(explicit: str | None = None) -> str | None:
    """Resolve and validate a ``fish-scales-ops`` 0.3.0 ``python/`` directory."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    env_p = os.environ.get("FSO_030_PATH", "").strip()
    if env_p:
        candidates.append(env_p)
    candidates.extend(_DEFAULT_030_CANDIDATES)

    for raw in candidates:
        cand = os.path.realpath(os.path.expanduser(raw))
        if cand == _V2_PYTHON_DIR:
            continue
        if os.path.isdir(cand) and os.path.isdir(os.path.join(cand, "fish_scales_ops")):
            return cand
    return None


def _slim_cpu_tensor(t: torch.Tensor) -> torch.Tensor:
    tc = t.detach()
    # Clone views/slices so we do not serialize huge backing storages.
    if not tc.is_contiguous() or tc.storage_offset() != 0:
        tc = tc.contiguous().clone()
    elif tc.numel() * tc.element_size() != tc.untyped_storage().nbytes():
        tc = tc.clone()
    return tc.cpu()


def _pack_obj(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return {"__fso_tensor__": True, "data": _slim_cpu_tensor(obj), "device": str(obj.device)}
    if isinstance(obj, dict):
        return {k: _pack_obj(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return {"__fso_tuple__": [_pack_obj(v) for v in obj]}
    if isinstance(obj, list):
        return [_pack_obj(v) for v in obj]
    return obj


def _unpack_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        if obj.get("__fso_tensor__"):
            return obj["data"]
        if "__fso_tuple__" in obj:
            return tuple(_unpack_obj(v) for v in obj["__fso_tuple__"])
        return {k: _unpack_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unpack_obj(v) for v in obj]
    return obj


def _encode_fn_spec(fn_or_code: str | tuple[str, str] | Callable[..., Any]) -> dict[str, Any]:
    if isinstance(fn_or_code, str):
        if ":" in fn_or_code and "\n" not in fn_or_code:
            mod, attr = fn_or_code.split(":", 1)
            return {"kind": "import", "module": mod.strip(), "attr": attr.strip()}
        return {"kind": "code", "source": textwrap.dedent(fn_or_code)}
    if isinstance(fn_or_code, tuple) and len(fn_or_code) == 2:
        return {"kind": "import", "module": str(fn_or_code[0]), "attr": str(fn_or_code[1])}
    if callable(fn_or_code):
        src = textwrap.dedent(inspect.getsource(fn_or_code))
        lines = src.splitlines()
        while lines and lines[0].lstrip().startswith("@"):
            lines.pop(0)
        return {"kind": "callable", "source": "\n".join(lines), "name": fn_or_code.__name__}
    raise TypeError(f"Unsupported fn_code_or_module_callable type: {type(fn_or_code).__name__}")


_WORKER_BOOTSTRAP = r"""
import importlib
import inspect
import json
import math
import os
import sys
import traceback

import torch

expected_root = os.path.realpath(os.environ["FSO_030_EXPECTED_PATH"])
if expected_root not in sys.path:
    sys.path.insert(0, expected_root)

import fish_scales_ops as fso  # noqa: E402

got_file = os.path.realpath(fso.__file__)
if not (got_file == expected_root or got_file.startswith(expected_root + os.sep)):
    raise RuntimeError(
        f"fish_scales_ops 0.3.0 import collision: got {got_file!r}, expected under {expected_root!r}"
    )

_DEFAULT_CUDA = "cuda:0" if torch.cuda.is_available() else "cpu"


def _restore_payload(obj, auto_cuda=False):
    if isinstance(obj, dict):
        if obj.get("__fso_tensor__"):
            t = obj["data"]
            dev_str = str(obj.get("device", "cpu"))
            if dev_str.startswith("cuda") and torch.cuda.is_available():
                return t.to(dev_str)
            if auto_cuda and torch.cuda.is_available():
                return t.to(_DEFAULT_CUDA)
            return t
        if "__fso_tuple__" in obj:
            return tuple(_restore_payload(v, auto_cuda=auto_cuda) for v in obj["__fso_tuple__"])
        return {k: _restore_payload(v, auto_cuda=auto_cuda) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_restore_payload(v, auto_cuda=auto_cuda) for v in obj]
    return obj


def _cpuize_result(obj):
    if isinstance(obj, torch.Tensor):
        t = obj.detach()
        if not t.is_contiguous() or t.storage_offset() != 0:
            t = t.contiguous().clone()
        return {"__fso_tensor__": True, "data": t.cpu()}
    if isinstance(obj, dict):
        return {k: _cpuize_result(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return {"__fso_tuple__": [_cpuize_result(v) for v in obj]}
    if isinstance(obj, list):
        return [_cpuize_result(v) for v in obj]
    return obj


def _exec_one(req_path, resp_path, state):
    req = torch.load(req_path, weights_only=False)
    spec = req["fn_spec"]
    payload = _restore_payload(req["payload"], auto_cuda=bool(req.get("auto_cuda", False)))
    kind = spec["kind"]
    if kind == "import":
        mod = importlib.import_module(spec["module"])
        fn = getattr(mod, spec["attr"])
        out = fn(fso, payload) if len(inspect.signature(fn).parameters) >= 2 else fn(payload)
    elif kind == "callable":
        ns = {"fso": fso, "torch": torch, "math": math, "os": os, "sys": sys, "state": state}
        exec(compile(spec["source"], "<fso_030_callable>", "exec"), ns)
        fn = ns[spec["name"]]
        out = fn(fso, payload) if len(inspect.signature(fn).parameters) >= 2 else fn(payload)
    elif kind == "code":
        ns = {
            "fso": fso,
            "torch": torch,
            "math": math,
            "os": os,
            "sys": sys,
            "payload": payload,
            "state": state,
            "result": None,
        }
        exec(compile(spec["source"], "<fso_030_snippet>", "exec"), ns)
        if "run" in ns and callable(ns["run"]):
            out = ns["run"](fso, payload) if len(inspect.signature(ns["run"]).parameters) >= 2 else ns["run"](payload)
        else:
            out = ns.get("result")
    else:
        raise ValueError(f"Unknown fn_spec kind: {kind!r}")

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    torch.save(_cpuize_result(out), resp_path)


mode = sys.argv[1]
if mode == "--oneshot":
    _exec_one(sys.argv[2], sys.argv[3], {})
elif mode == "--serve":
    req_fd = int(sys.argv[2])
    resp_fd = int(sys.argv[3])
    state = {}
    with os.fdopen(req_fd, "r", encoding="utf-8") as rx, os.fdopen(resp_fd, "w", encoding="utf-8") as tx:
        tx.write(json.dumps({"ready": True, "fso_file": got_file}) + "\n")
        tx.flush()
        for line in rx:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("cmd") == "quit":
                tx.write(json.dumps({"ok": True}) + "\n")
                tx.flush()
                break
            try:
                _exec_one(msg["req"], msg["resp"], state)
                tx.write(json.dumps({"ok": True}) + "\n")
            except Exception:
                tx.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
            tx.flush()
"""


def _worker_env(pkg_root: str, *, extra_pythonpath: str | None = None) -> dict[str, str]:
    real_root = os.path.realpath(pkg_root)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{real_root}{os.pathsep}{extra_pythonpath}" if extra_pythonpath else real_root
    env["FSO_030_EXPECTED_PATH"] = real_root
    return env


def _run_oneshot_with_root(
    pkg_root: str,
    fn_code_or_module_callable: str | tuple[str, str] | Callable[..., Any],
    payload_tensors: dict[str, Any] | None = None,
    *,
    auto_cuda: bool = False,
    extra_pythonpath: str | None = None,
    timeout_s: float = 180.0,
) -> Any:
    fn_spec = _encode_fn_spec(fn_code_or_module_callable)
    packed = _pack_obj(payload_tensors or {})
    real_root = os.path.realpath(pkg_root)

    with tempfile.TemporaryDirectory(prefix="fso_worker_") as td:
        req_path = os.path.join(td, "req.pt")
        resp_path = os.path.join(td, "resp.pt")
        torch.save({"fn_spec": fn_spec, "payload": packed, "auto_cuda": bool(auto_cuda)}, req_path)

        proc = subprocess.Popen(
            [sys.executable, "-c", _WORKER_BOOTSTRAP, "--oneshot", req_path, resp_path],
            env=_worker_env(real_root, extra_pythonpath=extra_pythonpath),
            cwd=td,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            out_s, err_s = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise
        finally:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(
                f"isolated worker ({real_root}) failed (rc={proc.returncode}):\nSTDOUT:\n{out_s}\nSTDERR:\n{err_s}"
            )
        raw = torch.load(resp_path, weights_only=False)
        return _unpack_obj(raw)


def run_in_fso_030(
    fso_030_path: str,
    fn_code_or_module_callable: str | tuple[str, str] | Callable[..., Any],
    payload_tensors: dict[str, Any] | None = None,
    *,
    auto_cuda: bool = False,
    timeout_s: float = 180.0,
) -> Any:
    """Execute ``fn_code_or_module_callable`` in an isolated 0.3.0 worker subprocess."""
    real_030 = resolve_fso_030_path(fso_030_path)
    if real_030 is None:
        raise FileNotFoundError(f"Cannot locate fish-scales-ops 0.3.0 at {fso_030_path!r}")
    return _run_oneshot_with_root(
        real_030, fn_code_or_module_callable, payload_tensors, auto_cuda=auto_cuda, timeout_s=timeout_s
    )


def run_in_fso_v2(
    fn_code_or_module_callable: str | tuple[str, str] | Callable[..., Any],
    payload_tensors: dict[str, Any] | None = None,
    *,
    auto_cuda: bool = False,
    timeout_s: float = 180.0,
) -> Any:
    """Execute ``fn_code_or_module_callable`` in an isolated V2 worker subprocess."""
    repo_root = os.path.dirname(_V2_PYTHON_DIR)
    return _run_oneshot_with_root(
        _V2_PYTHON_DIR,
        fn_code_or_module_callable,
        payload_tensors,
        auto_cuda=auto_cuda,
        extra_pythonpath=repo_root,
        timeout_s=timeout_s,
    )


class Fso030Session:
    """Isolated 0.3.0 worker session (persistent on Default GPUs, sequential one-shot on Exclusive_Process GPUs)."""

    def __init__(
        self,
        fso_030_path: str,
        *,
        startup_timeout_s: float = 60.0,
        exclusive_mode: bool = False,
    ) -> None:
        real_030 = resolve_fso_030_path(fso_030_path)
        if real_030 is None:
            raise FileNotFoundError(f"Cannot locate fish-scales-ops 0.3.0 at {fso_030_path!r}")
        self.fso_030_path = real_030
        self.exclusive_mode = bool(exclusive_mode)
        self._closed = False
        self._counter = 0
        self._proc = None
        self._tx = None
        self._rx = None
        self._log_file = None
        self._tmpdir_obj = None

        if self.exclusive_mode:
            self.fso_file = os.path.join(real_030, "fish_scales_ops", "__init__.py")
            return

        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="fso_030_sess_")
        self._tmpdir = self._tmpdir_obj.name
        req_r, req_w = os.pipe()
        resp_r, resp_w = os.pipe()
        self._log_path = os.path.join(self._tmpdir, "worker.log")
        self._log_file = open(self._log_path, "w+", encoding="utf-8")

        req_w_wrapped = False
        resp_r_wrapped = False
        try:
            try:
                self._proc = subprocess.Popen(
                    [sys.executable, "-c", _WORKER_BOOTSTRAP, "--serve", str(req_r), str(resp_w)],
                    env=_worker_env(real_030),
                    cwd=self._tmpdir,
                    stdout=self._log_file,
                    stderr=subprocess.STDOUT,
                    pass_fds=(req_r, resp_w),
                )
            finally:
                os.close(req_r)
                os.close(resp_w)

            self._tx = os.fdopen(req_w, "w", encoding="utf-8")
            req_w_wrapped = True
            self._rx = os.fdopen(resp_r, "r", encoding="utf-8")
            resp_r_wrapped = True

            ready_msg = self._read_reply(timeout_s=startup_timeout_s)
            if not ready_msg.get("ready"):
                raise RuntimeError(f"0.3.0 session failed handshake: {ready_msg}")
            self.fso_file = str(ready_msg["fso_file"])
        except BaseException:
            if not req_w_wrapped:
                try:
                    os.close(req_w)
                except OSError:
                    pass
            if not resp_r_wrapped:
                try:
                    os.close(resp_r)
                except OSError:
                    pass
            self.close()
            raise

    def _tail_log(self) -> str:
        try:
            self._log_file.flush()
            with open(self._log_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()[-4000:]
        except OSError:
            return ""

    def _read_reply(self, timeout_s: float) -> dict[str, Any]:
        rlist, _, _ = select.select([self._rx], [], [], timeout_s)
        if not rlist:
            raise TimeoutError(
                f"0.3.0 worker timed out after {timeout_s:.1f}s.\nWorker log:\n{self._tail_log()}"
            )
        line = self._rx.readline()
        if not line:
            rc = self._proc.poll()
            raise RuntimeError(
                f"0.3.0 worker exited unexpectedly (rc={rc}).\nWorker log:\n{self._tail_log()}"
            )
        return json.loads(line)

    def run(
        self,
        fn_code_or_module_callable: str | tuple[str, str] | Callable[..., Any],
        payload_tensors: dict[str, Any] | None = None,
        *,
        auto_cuda: bool = False,
        timeout_s: float = 180.0,
    ) -> Any:
        """Execute a function or code snippet in the 0.3.0 worker."""
        if self._closed:
            raise RuntimeError("Fso030Session is closed")
        if self.exclusive_mode:
            return run_in_fso_030(
                self.fso_030_path,
                fn_code_or_module_callable,
                payload_tensors,
                auto_cuda=auto_cuda,
                timeout_s=timeout_s,
            )
        self._counter += 1
        idx = self._counter
        req_path = os.path.join(self._tmpdir, f"req_{idx}.pt")
        resp_path = os.path.join(self._tmpdir, f"resp_{idx}.pt")

        fn_spec = _encode_fn_spec(fn_code_or_module_callable)
        packed = _pack_obj(payload_tensors or {})
        torch.save({"fn_spec": fn_spec, "payload": packed, "auto_cuda": bool(auto_cuda)}, req_path)

        try:
            self._tx.write(json.dumps({"cmd": "run", "req": req_path, "resp": resp_path}) + "\n")
            self._tx.flush()
            ack = self._read_reply(timeout_s=timeout_s)
            if not ack.get("ok"):
                raise RuntimeError(f"0.3.0 worker error:\n{ack.get('error', 'unknown error')}")
            raw = torch.load(resp_path, weights_only=False)
            return _unpack_obj(raw)
        except TimeoutError:
            self.close()
            raise
        finally:
            for p in (req_path, resp_path):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

    def run_v2(
        self,
        fn_code_or_module_callable: str | tuple[str, str] | Callable[..., Any],
        payload_tensors: dict[str, Any] | None = None,
        *,
        auto_cuda: bool = False,
        timeout_s: float = 180.0,
    ) -> Any:
        """Execute a function in an isolated V2 worker (used on Exclusive_Process GPUs)."""
        return run_in_fso_v2(
            fn_code_or_module_callable,
            payload_tensors,
            auto_cuda=auto_cuda,
            timeout_s=timeout_s,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.exclusive_mode:
            return
        try:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    if self._tx is not None:
                        self._tx.write(json.dumps({"cmd": "quit"}) + "\n")
                        self._tx.flush()
                    self._proc.wait(timeout=3)
                except Exception:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=2)
                    except Exception:
                        self._proc.kill()
                        try:
                            self._proc.wait(timeout=2)
                        except Exception:
                            pass
        finally:
            for f in (self._tx, self._rx, self._log_file):
                if f is not None:
                    try:
                        f.close()
                    except Exception:
                        pass
            if self._tmpdir_obj is not None:
                self._tmpdir_obj.cleanup()

    def __enter__(self) -> "Fso030Session":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _compare_values(
    actual: Any,
    ref: Any,
    *,
    bit_exact: bool,
    dtype: Any,
    rtol: float | None,
    atol: float | None,
    min_cos: float | None,
    max_rel_l2: float | None,
    msg: str,
) -> None:
    if isinstance(actual, torch.Tensor) and isinstance(ref, torch.Tensor):
        if bit_exact:
            assert_bit_exact(actual, ref, msg=msg)
        else:
            assert_close(
                actual,
                ref,
                dtype=dtype,
                rtol=rtol,
                atol=atol,
                min_cos=min_cos,
                max_rel_l2=max_rel_l2,
                msg=msg,
            )
        return
    if isinstance(actual, (tuple, list)) and isinstance(ref, (tuple, list)):
        if len(actual) != len(ref):
            raise AssertionError(f"{msg}: length mismatch {len(actual)} vs {len(ref)}")
        for idx, (a_i, r_i) in enumerate(zip(actual, ref)):
            _compare_values(
                a_i,
                r_i,
                bit_exact=bit_exact,
                dtype=dtype,
                rtol=rtol,
                atol=atol,
                min_cos=min_cos,
                max_rel_l2=max_rel_l2,
                msg=f"{msg}[{idx}]" if msg else f"item[{idx}]",
            )
        return
    if isinstance(actual, dict) and isinstance(ref, dict):
        if set(actual.keys()) != set(ref.keys()):
            raise AssertionError(f"{msg}: key mismatch {set(actual.keys()) ^ set(ref.keys())}")
        for k in sorted(actual.keys()):
            _compare_values(
                actual[k],
                ref[k],
                bit_exact=bit_exact,
                dtype=dtype,
                rtol=rtol,
                atol=atol,
                min_cos=min_cos,
                max_rel_l2=max_rel_l2,
                msg=f"{msg}.{k}" if msg else str(k),
            )
        return
    if actual != ref:
        raise AssertionError(f"{msg}: scalar mismatch {actual!r} vs {ref!r}")


def compare_against_030(
    v2_out: Any,
    fn_030: str | tuple[str, str] | Callable[..., Any],
    payload: dict[str, Any] | None = None,
    *,
    fso_030_path: str | None = None,
    session: Fso030Session | None = None,
    bit_exact: bool = False,
    dtype: Any = None,
    rtol: float | None = None,
    atol: float | None = None,
    min_cos: float | None = None,
    max_rel_l2: float | None = None,
    msg: str = "",
) -> Any:
    """Run ``fn_030`` in isolated 0.3.0 worker and assert parity against ``v2_out``."""
    if session is not None:
        ref_out = session.run(fn_030, payload)
    elif fso_030_path is not None:
        ref_out = run_in_fso_030(fso_030_path, fn_030, payload)
    else:
        raise ValueError("compare_against_030 requires either session or fso_030_path")

    _compare_values(
        v2_out,
        ref_out,
        bit_exact=bit_exact,
        dtype=dtype,
        rtol=rtol,
        atol=atol,
        min_cos=min_cos,
        max_rel_l2=max_rel_l2,
        msg=msg,
    )
    return ref_out


__all__ = [
    "resolve_fso_030_path",
    "run_in_fso_030",
    "run_in_fso_v2",
    "Fso030Session",
    "compare_against_030",
]
