# Official `0.3.0` (`a2f23342`) Benchmark Harness Compatibility Diff Audit

Reference specification: `docs/perf/V2_POINTWISE_CONTRACT.md` (Section 2).
Upstream `0.3.0` tree: `/home/aniya/fish-scales-ops/bench` (`a2f23342919254b661556c9f379e76dbce4aea29`).

## 1. 100% Byte-for-Byte Verbatim `0.3.0` Files (SHA256 Verified)

| `0.3.0` Source (`bench/...`) | V2 Worktree Destination (`bench/...`) | SHA256 |
|---|---|---|
| `gemm/python/render_perf_docs.py` | `gemm/python/render_perf_docs.py` | `98ba8c0756d542aefd90c2bffc0c6bcffee93d2f449e2230ffbd7f4d90875165` |
| `gemm/python/bench_cubic.py` | `gemm/python/bench_cubic.py` | `4a2adcf3f2d81047128c8c6b0a429f956d83a57e6c54aee0d0ca6d951c7c9be6` |
| `gemm/python/bench_moe_qwen3_35a3.py` | `gemm/python/bench_moe_qwen3_35a3.py` | `1e45e9eb35b305bce19ba5631f0322a8334899a91cf54e1875d010a654082d6d` |
| `gemm/python/serving_cases.py` | `gemm/python/serving_cases.py` | `7e1a039efa84cc9ab68d830f0feb291df42bfb8340f3d65aa31a63a4d3d591c4` |
| `env/.gitattributes` | `env/.gitattributes` | `49af14f59d758ff61d68886dcc4293caef09b47e71eafab82f455c3d8739605f` |
| `env/KIT_COMMIT` | `env/KIT_COMMIT` | `2070743a71dbdccd323f1848e8f9f1fd893081c4e779f9f5a3cebcee6b2e467d` |
| `env/h200.lock.json` | `env/h200.030_orig.lock.json` | `e1627ce0b95bbfd0fd3e7b36cd326d4a843ae425d19f83e455057dbae826f907` |
| `env/b300.lock.json` | `env/b300.030_orig.lock.json` | `52b4c15975cec0af544002a8608d0da7892101bad5fab7e35c57424ddb44ac64` |
| `env/5090.lock.json` | `env/5090.030_orig.lock.json` | `8483435445e24f8a6f0f7218b43e1c969d7b71f48aa004ca7d2fc8948975bdea` |
| `attention/bench_qwen3_llama3.py` | `attention/bench_qwen3_llama3_030.py` | `4cd7f61d5f20f320091ac7c56a3e99c8f74df16224171f759d423b429247cfdf` |
| `attention/bench_extend_vs_flashinfer.py` | `attention/bench_extend_vs_flashinfer_030.py` | `33559255db7d3cc28ffc400d17f58bef26147d2010fdfbeb58afc8345db11aca` |

> Note: V2's pre-existing `bench/perf_report.py` and `bench/run_perf_sm120.py` are left untouched; `0.3.0`'s official `perf_report.py` lives at `bench/gemm/python/perf_report.py` as in `0.3.0`.

## 2. `bench/run_perf.py` (5 Surgical Compatibility Edits)

1. `validate_lock()`: allow `jit_compiler_sm90_prefix: null` on `sm: 90` (`h200.lock.json`) so both `0.3.0` (bundled NVRTC) and `V2 0.4.0` (pure CuTe-DSL AOT, zero NVRTC JIT) pass preflight under the same lock.
2. `step_environment()`: only prepend `--fso-path` onto `PYTHONPATH` when `e["fso"]` is `True`, keeping comparator-only environments (`"fso": false`, e.g. B300's `fso-vllm` on `torch 2.14.0`) isolated from a `torch 2.13.0` `0.3.0` `--fso-path`.
3. `PROBE_SRC` + `fso_identity()`: when `fish_scales_ops._C` is absent (`V2 0.4.0`), hash `python/fish_scales_ops/_lib/libfso_kernels_*.so` into `extension` / `extension_sha256` / `aot_extensions_sha256` (or `None` cleanly on a CPU dry-run prior to `aot_build.py`).
4. `_resolve_fso_provenance()` + `fso_identity()` + `preflight()`: when `build_info().get("commit")` is `None` (source builds of `0.3.0` or `V2`), walk upward from `fso.__file__` / `--fso-path` checking `os.path.exists(..., ".git")` (both `.git` directories and `.git` worktree pointer files) to record `git rev-parse HEAD` (`commit`) and `git status --porcelain` (`git_dirty`), plus canonical `source_tree_sha256` over `csrc/`, `kernels/`, and `python/fish_scales_ops/` (excluding `_nvrtc/`, `__pycache__/`, `build/`, `_lib/`, and binary `.so`/`.o`/`.cubin`/`.pyc`), falling back to `commit = f"src_sha256:{src_sha}"` on non-git kits (`5090:~/fso-030-kit` or tar-synced remote directories) so `fso.commit` is never `null`.
5. `InheritedLock` + `acquire_flock()` + `run()`: re-entrant GPU lock acquisition when `run_perf.py` is invoked inside an outer `flock` or `~/bin/gpulock` wrapper holding the same lock inode (walking ancestor PIDs via `/proc/<pid>/stat` and matching `/proc/<anc_pid>/fd/*` `(st_dev, st_ino)` + `FLOCK` in `/proc/<anc_pid>/fdinfo/*`, or `GPULOCK_HELD` in `os.environ`), recording `"inherited_from_ancestor": True` in `manifest["gpu_lock"]` with a safe no-op close in `finally:`, while still acquiring/blocking via `fcntl.flock` normally when run standalone or contending against an unrelated process.

```diff
--- 0.3.0:bench/run_perf.py
+++ V2:bench/run_perf.py
@@ -257,8 +257,8 @@
         cm = gpu["compute_mode"]
         if cm is not None and (cm.get("set") not in MODE_ARG.values() or not isinstance(cm.get("restore"), bool)):
             problems.append(f"gpu.compute_mode: 'set' must be one of {sorted(MODE_ARG.values())} and 'restore' a boolean")
-    if lock["sm"] == 90 and not lock["jit_compiler_sm90_prefix"]:
-        problems.append("lock: an sm_90 lock must name the expected jit_compiler_sm90() prefix")
+    if isinstance(lock["jit_compiler_sm90_prefix"], str) and not lock["jit_compiler_sm90_prefix"]:
+        problems.append("lock: jit_compiler_sm90_prefix must be null or a non-empty prefix string")
     for k, v in lock["bench_env"].items():
         if not (isinstance(k, str) and isinstance(v, str)):
             problems.append(f"bench_env: {k!r} must map to a string")
@@ -417,7 +417,7 @@
     setv.update(e["env"])
     setv["PATH"] = os.pathsep.join([os.path.dirname(e["python"])] + list(e["path_prepend"])
                                    + ([base["PATH"]] if base.get("PATH") else []))
-    pythonpath = ([fso_path] if fso_path else []) + list(e["pythonpath_overlays"])
+    pythonpath = ([fso_path] if (fso_path and e["fso"]) else []) + list(e["pythonpath_overlays"])
     if pythonpath:
         setv["PYTHONPATH"] = os.pathsep.join(pythonpath)
     if cvd is not None:
@@ -498,7 +498,7 @@
 # Runs in each environment's interpreter with no GPU visible. argv: the distribution names (JSON), then "1"/"0" for
 # "import fish_scales_ops" and "1"/"0" for "ask it for the sm_90 JIT compiler". Prints one line, PROBE <json>.
 PROBE_SRC = r'''
-import hashlib, json, sys
+import hashlib, json, os, sys
 out = {"executable": sys.executable, "prefix": sys.prefix, "python_version": "%d.%d.%d" % tuple(sys.version_info[:3])}
 names, want_fso, want_jit = json.loads(sys.argv[1]), sys.argv[2] == "1", sys.argv[3] == "1"
 from importlib import metadata
@@ -527,13 +527,37 @@
         else:
             f["build_info"] = None
         ext = getattr(getattr(fso, "_C", None), "__file__", None)
-        f["extension"] = ext
         if ext:
+            f["extension"] = ext
             h = hashlib.sha256()
             with open(ext, "rb") as fh:
                 for chunk in iter(lambda: fh.read(1 << 20), b""):
                     h.update(chunk)
             f["extension_sha256"] = h.hexdigest()
+        else:
+            lib_dir = os.path.join(os.path.dirname(os.path.abspath(fso.__file__)), "_lib")
+            libs = (sorted(fn for fn in os.listdir(lib_dir)
+                           if fn.startswith("libfso_kernels_") and fn.endswith(".so"))
+                    if os.path.isdir(lib_dir) else [])
+            if libs:
+                aot = {}
+                for fn in libs:
+                    h = hashlib.sha256()
+                    with open(os.path.join(lib_dir, fn), "rb") as fh:
+                        for chunk in iter(lambda: fh.read(1 << 20), b""):
+                            h.update(chunk)
+                    aot[fn] = h.hexdigest()
+                f["aot_extensions_sha256"] = aot
+                f["extension"] = ",".join(os.path.join(lib_dir, fn) for fn in libs)
+                if len(libs) == 1:
+                    f["extension_sha256"] = aot[libs[0]]
+                else:
+                    hc = hashlib.sha256()
+                    for fn in libs:
+                        hc.update(("%s:%s\n" % (fn, aot[fn])).encode("utf-8"))
+                    f["extension_sha256"] = hc.hexdigest()
+            else:
+                f["extension"] = None
         if want_jit:
             try:
                 f["jit_compiler_sm90"] = torch.ops.fish_scales_ops.jit_compiler_sm90()
@@ -565,13 +589,121 @@
     return json.loads(line[6:]), None
 
 
-def fso_identity(f):
+_FSO_SRC_EXTS = (".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc", ".c")
+_FSO_EXCLUDE_DIRS = {"__pycache__", "_nvrtc", "build", "_lib", ".git", ".pytest_cache", "dist", "egg-info"}
+_FSO_EXCLUDE_EXTS = (".so", ".o", ".a", ".cubin", ".ptx", ".fatbin", ".pyc", ".pyo")
+
+
+def _find_git_root(start):
+    if not start:
+        return None
+    roots = []
+    for base in (os.path.abspath(start), os.path.realpath(start)):
+        if base not in roots:
+            roots.append(base)
+    for cur in roots:
+        if os.path.isfile(cur):
+            cur = os.path.dirname(cur)
+        while True:
+            if os.path.exists(os.path.join(cur, ".git")):
+                return cur
+            parent = os.path.dirname(cur)
+            if parent == cur:
+                break
+            cur = parent
+    return None
+
+
+def _compute_fso_source_tree_sha256(fso_file, fso_path):
+    origin = fso_file or fso_path
+    if not origin:
+        return None
+    ap = os.path.abspath(origin)
+    if os.path.isfile(ap):
+        pkg_dir = os.path.dirname(ap)
+        parent = os.path.dirname(pkg_dir)
+        tree_root = os.path.dirname(parent) if os.path.basename(parent) == "python" else parent
+    elif os.path.basename(ap) == "python":
+        tree_root = os.path.dirname(ap)
+        pkg_dir = os.path.join(ap, "fish_scales_ops")
+    elif os.path.basename(ap) == "fish_scales_ops":
+        pkg_dir = ap
+        parent = os.path.dirname(ap)
+        tree_root = os.path.dirname(parent) if os.path.basename(parent) == "python" else parent
+    else:
+        tree_root = ap
+        pkg_dir = os.path.join(ap, "python", "fish_scales_ops")
+        if not os.path.isdir(pkg_dir):
+            pkg_dir = os.path.join(ap, "fish_scales_ops")
+    scan = []
+    for sub in ("csrc", "kernels"):
+        cand = os.path.join(tree_root, sub)
+        if os.path.isdir(cand):
+            scan.append((sub, cand))
+    if os.path.isdir(pkg_dir):
+        scan.append(("python/fish_scales_ops", pkg_dir))
+    files = []
+    for prefix, rdir in scan:
+        for dirpath, dirnames, filenames in os.walk(rdir):
+            dirnames[:] = sorted(d for d in dirnames if d not in _FSO_EXCLUDE_DIRS and not d.endswith(".egg-info"))
+            for fn in sorted(filenames):
+                if fn.endswith(_FSO_EXCLUDE_EXTS) or ".so." in fn:
+                    continue
+                if not fn.endswith(_FSO_SRC_EXTS):
+                    continue
+                full = os.path.join(dirpath, fn)
+                rel_p = os.path.join(prefix, os.path.relpath(full, rdir)).replace(os.sep, "/")
+                files.append((rel_p, full))
+    if not files:
+        return None
+    files.sort(key=lambda x: x[0])
+    h = hashlib.sha256()
+    for rel_p, full in files:
+        h.update(rel_p.encode("utf-8"))
+        h.update(b"\0")
+        try:
+            with open(full, "rb") as fh:
+                for chunk in iter(lambda: fh.read(65536), b""):
+                    h.update(chunk)
+        except OSError:
+            continue
+        h.update(b"\0")
+    return h.hexdigest()
+
+
+def _resolve_fso_provenance(fso_file, fso_path):
+    git_root = _find_git_root(fso_file) or _find_git_root(fso_path)
+    git_commit, git_dirty = None, None
+    if git_root:
+        try:
+            p = subprocess.run(["git", "-C", git_root, "rev-parse", "HEAD"],
+                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
+                               universal_newlines=True, timeout=15)
+            if p.returncode == 0 and p.stdout.strip():
+                git_commit = p.stdout.strip()
+            st = subprocess.run(["git", "-C", git_root, "status", "--porcelain"],
+                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
+                                universal_newlines=True, timeout=30)
+            if st.returncode == 0:
+                git_dirty = bool(st.stdout.strip())
+        except (OSError, subprocess.SubprocessError):
+            pass
+    src_sha = _compute_fso_source_tree_sha256(fso_file, fso_path)
+    return {"git_root": git_root, "git_commit": git_commit, "git_dirty": git_dirty, "source_tree_sha256": src_sha}
+
+
+def fso_identity(f, fso_path=None):
     """The fish_scales_ops identity of one probe, as the manifest records it."""
     bi = f.get("build_info")
     source_build = not isinstance(bi, dict) or bool(bi.get("source_build"))
+    commit = bi.get("commit") if isinstance(bi, dict) else None
+    prov = _resolve_fso_provenance(f.get("file"), fso_path)
+    if commit is None:
+        commit = prov["git_commit"] or (f"src_sha256:{prov['source_tree_sha256']}" if prov["source_tree_sha256"] else None)
     return {"version": f.get("version"), "build_info": bi, "source_build": source_build,
-            "commit": bi.get("commit") if isinstance(bi, dict) else None, "file": f.get("file"),
-            "extension": f.get("extension"), "extension_sha256": f.get("extension_sha256"),
+            "commit": commit, "git_dirty": prov["git_dirty"], "source_tree_sha256": prov["source_tree_sha256"],
+            "file": f.get("file"), "extension": f.get("extension"), "extension_sha256": f.get("extension_sha256"),
+            "aot_extensions_sha256": f.get("aot_extensions_sha256"),
             "jit_compiler_sm90": f.get("jit_compiler_sm90"), "torch": f.get("torch")}
 
 
@@ -636,7 +768,11 @@
                 found = got if got else "unavailable (" + str(f.get("jit_compiler_sm90_error")) + ")"
                 drift.append({"what": "jit_compiler_sm90", "env": name, "lock": prefix + "...", "found": found,
                               "text": f"{name}: jit_compiler_sm90() is {found!r} (lock: starts with {prefix!r})"})
-        identities[name] = fso_identity(f)
+        ident = fso_identity(f, fso_path)
+        f.setdefault("commit", ident["commit"])
+        f.setdefault("git_dirty", ident["git_dirty"])
+        f.setdefault("source_tree_sha256", ident["source_tree_sha256"])
+        identities[name] = ident
     if identities:
         first = "main" if "main" in identities else next(iter(identities))
         res["fso"] = identities[first]
@@ -770,7 +906,9 @@
         if f and not f.get("import_error"):
             bi = f.get("build_info")
             log(f"    fish_scales_ops {f.get('version')} from {f.get('file')}; "
+                + f"commit {f.get('commit')}" + (" (dirty)" if f.get("git_dirty") else "") + "; "
                 + ("build_info() " + json.dumps(bi, default=str) if bi else "no build_info() (a source build)")
+                + f"; source_tree_sha256 {(f.get('source_tree_sha256') or '?')[:16]}"
                 + f"; extension sha256 {(f.get('extension_sha256') or '?')[:16]}"
                 + (f"; jit_compiler_sm90() {f['jit_compiler_sm90']!r}" if f.get("jit_compiler_sm90") else ""))
     c = pre.get("card")
@@ -988,6 +1126,93 @@
     return rec, t0, t1
 
 
+class InheritedLock:
+    """Sentinel returned by acquire_flock() when an ancestor flock/gpulock already holds the card lock."""
+    inherited_from_ancestor = True
+
+    def __init__(self, path, ancestor_pid=None, via="proc_fd"):
+        self.path = path
+        self.ancestor_pid = ancestor_pid
+        self.via = via
+
+    def close(self):
+        pass
+
+
+def _proc_ppid(pid):
+    try:
+        with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as fh:
+            st = fh.read()
+        rp = st.rfind(")")
+        if rp != -1:
+            fields = st[rp + 2:].split()
+            if len(fields) >= 2:
+                return int(fields[1])
+    except (OSError, ValueError):
+        pass
+    return None
+
+
+def _pid_holds_lock_inode(pid, target_key, skip_fd=None):
+    fd_dir = f"/proc/{pid}/fd"
+    try:
+        entries = os.listdir(fd_dir)
+    except OSError:
+        return False
+    for name in entries:
+        if skip_fd is not None and name == str(skip_fd):
+            continue
+        try:
+            st = os.stat(os.path.join(fd_dir, name))
+        except OSError:
+            continue
+        if (st.st_dev, st.st_ino) != target_key:
+            continue
+        try:
+            with open(f"/proc/{pid}/fdinfo/{name}", "r", encoding="utf-8", errors="replace") as fh:
+                info = fh.read()
+            if "FLOCK" in info:
+                return True
+        except OSError:
+            if pid != os.getpid():
+                return True
+    return False
+
+
+def _detect_ancestor_lock(path, open_fd):
+    try:
+        tst = os.fstat(open_fd)
+        target_key = (tst.st_dev, tst.st_ino)
+    except OSError:
+        target_key = None
+    ancestors = []
+    pid = os.getppid()
+    seen = {os.getpid()}
+    while pid is not None and pid > 1 and pid not in seen:
+        seen.add(pid)
+        ancestors.append(pid)
+        pid = _proc_ppid(pid)
+    if target_key is not None:
+        for anc_pid in ancestors:
+            if _pid_holds_lock_inode(anc_pid, target_key):
+                return InheritedLock(path, ancestor_pid=anc_pid, via="proc_fd")
+        if _pid_holds_lock_inode(os.getpid(), target_key, skip_fd=open_fd):
+            return InheritedLock(path, ancestor_pid=os.getppid(), via="inherited_fd")
+    if os.environ.get("GPULOCK_HELD"):
+        holder = None
+        for anc_pid in ancestors:
+            try:
+                with open(f"/proc/{anc_pid}/cmdline", "rb") as fh:
+                    cmd = fh.read().decode("utf-8", errors="replace").lower()
+                if "gpulock" in cmd:
+                    holder = anc_pid
+                    break
+            except OSError:
+                continue
+        return InheritedLock(path, ancestor_pid=holder, via="GPULOCK_HELD")
+    return None
+
+
 def acquire_flock(path, wait_s):
     try:
         fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
@@ -1001,9 +1226,13 @@
             fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
             return fd
         except OSError as e:
-            if e.errno not in (errno.EAGAIN, errno.EACCES):
+            if e.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                 os.close(fd)
                 raise
+            inh = _detect_ancestor_lock(path, fd)
+            if inh is not None:
+                os.close(fd)
+                return inh
         if time.time() >= deadline:
             os.close(fd)
             return None
@@ -1107,7 +1336,14 @@
         man["gpu_lock"]["waited_s"] = round(time.time() - t_lock, 1)
         if fd is None:
             raise Refused(EXIT_LOCK, f"the GPU lock {lock['gpu']['lock_file']} stayed busy for {args.lock_wait} s")
-        log(f"GPU lock held after {man['gpu_lock']['waited_s']} s")
+        if isinstance(fd, InheritedLock):
+            man["gpu_lock"]["inherited_from_ancestor"] = True
+            man["gpu_lock"]["ancestor_pid"] = fd.ancestor_pid
+            man["gpu_lock"]["via"] = fd.via
+            log(f"GPU lock inherited from ancestor (pid {fd.ancestor_pid}, via {fd.via}) after {man['gpu_lock']['waited_s']} s")
+        else:
+            man["gpu_lock"]["inherited_from_ancestor"] = False
+            log(f"GPU lock held after {man['gpu_lock']['waited_s']} s")
         apps = compute_apps(card["uuid"])
         if apps:
             raise Refused(EXIT_BUSY, f"the card has compute process(es), not queueing behind them: {'; '.join(apps)}")
@@ -1183,9 +1419,13 @@
                                                    "now": card_field(card["uuid"], "compute_mode")}
             log(f"compute mode restore: {man['compute_mode']['restored']}")
         if fd is not None:
-            fcntl.flock(fd, fcntl.LOCK_UN)
-            os.close(fd)
-            log("GPU lock released")
+            if isinstance(fd, InheritedLock):
+                fd.close()
+                log("GPU lock left with ancestor holder")
+            else:
+                fcntl.flock(fd, fcntl.LOCK_UN)
+                os.close(fd)
+                log("GPU lock released")
         man["end_utc"] = iso()
         write_json_atomic(mpath, man)
     if man["steps"]:
```

## 3. `bench/perf_suite.py` (All Live Comparators Enabled per Machine)

- **H200 (`SUITES["h200"]`)**: **0 lines changed** vs `0.3.0` — all 23 steps (`dense`, `moe`, `shared`, `moe_ref` (`sglang 0.5.20` Triton + `sgl-deep-gemm 0.2.0`), `mlp_ref` (`sglang` + `cuBLAS`), and `serving` (`fso` + `sglang` Triton + `deep_gemm`)) run unchanged in `/home/aniya/venvs/fso-bench` + `expecttest` overlay.
- **B300 (`SUITES["b300"]`)**: keeps all FSO + Dense `cuBLAS scaled_mm (smm)` + `torch_grouped_bf16_layer,torch_smm_mxfp8_layer` (`ref_30a3`, `ref_35a3`, `ref_35a3_shared`) steps in `env="main"` (`/home/aniya/venvs/fso-extreme`), omits uninstalled `sglang`/`trtllm_gen` steps, and routes `vLLM 0.34.0` (`vllm_30a3`, `vllm_35a3`, `kern_vllm_*`, `mlp_ref_vllm`, `srv_skew_ref_*`) + `FlashInfer 0.7.3` (`kern_fi_*`) comparators to `env="vllm"` (`/home/aniya/venvs/fso-vllm`).
- **RTX 5090 (`SUITES["5090"]`)**: runs all FSO + Dense `cuBLAS MXFP8 (smm)` + MoE `torch_grouped_bf16_layer*` / `torch_smm_mxfp8_layer*` (eager, compiled, shared, max-autotune) + serving FSO steps in `env="main"` (`/home/aniya/venvs/fso-481`), omitting uninstalled `sglang`/`fi`/`vllm` environments.

```diff
--- 0.3.0:bench/perf_suite.py
+++ V2:bench/perf_suite.py
@@ -92,20 +92,12 @@
 
 # ----------------------------------------------------------------------------- RTX 5090 (sm_120)
 def _moe_family_5090(f):
-    """chain.sh moe_family(): the family's fso rows, layer comparators and kernel-level comparators."""
+    """chain.sh moe_family(): the family's fso rows and torch-native layer comparators available in fso-481."""
     s = MOE[f]
     return [
         step(f"fso_{f}", "main", s, ["--run", "--impls", "fso_mxfp8_grouped,fso_mxfp8_layer"], f"perf_moe_qwen3_{f}_5090.jsonl", "moe"),
-        step(f"new_{f}", "main", s, ["--run", "--impls", "vllm_bf16,vllm_fp8b,torch_grouped_bf16_layer,torch_grouped_bf16_layer_compiled,"
+        step(f"new_{f}", "main", s, ["--run", "--impls", "torch_grouped_bf16_layer,torch_grouped_bf16_layer_compiled,"
                                      "torch_smm_mxfp8_layer,torch_smm_mxfp8_layer_compiled"], f"ref_new_{f}_5090.jsonl", "moe_ref"),
-        step(f"trt_{f}", "main", s, ["--run", "--impls", "trtllm_cutlass_bf16,trtllm_cutlass_fp8"], f"ref_trt_{f}_5090.jsonl", "moe_ref"),
-        step(f"sgl020_{f}", "sglang", s, ["--run", "--impls", "triton_bf16,triton_fp8b"], f"ref_sgl020_{f}_5090.jsonl", "moe_ref"),
-        step(f"kern_vllm_{f}", "main", s, ["--run", "--impls", "vllm_triton_grouped_fp8b,vllm_triton_grouped_bf16", "--projs", "gate_up,down"],
-             f"ref_kern_c1_vllm_{f}_5090.jsonl", "moe_kern"),
-        step(f"kern_sgl_{f}", "sglang", s, ["--run", "--impls", "sgl_triton_grouped_fp8b,sgl_triton_grouped_bf16", "--projs", "gate_up,down"],
-             f"ref_kern_c1_sgl_{f}_5090.jsonl", "moe_kern"),
-        step(f"kern_fi_{f}", "fi", s, ["--run", "--impls", "fi_cudnn_grouped_mxfp8,fi_cudnn_grouped_bf16", "--projs", "gate_up,down"],
-             f"ref_kern_c1_fi_{f}_5090.jsonl", "moe_kern"),
     ]
 
 
@@ -125,9 +117,11 @@
     # card 21's half of chain.sh: Family B, then the dense tables (A, B, C, then the MLP block)
     _moe_family_5090("30a3")
     + [_5090_dense["A"], _5090_dense["B"], _5090_dense["C"], _5090_dense["mlp"]]
-    # card 22's half: Family C and the routed + shared block
+    # card 22's half: Family C and the routed + shared block (+ torch-native shared comparators)
     + _moe_family_5090("35a3")
-    + [step("shared_35a3", "main", MOE_C, ["--run", "--impls", "fso_mxfp8_layer_shared"], "perf_moe_qwen3_35a3_shared_5090.jsonl", "shared")]
+    + [step("shared_35a3", "main", MOE_C, ["--run", "--impls", "fso_mxfp8_layer_shared"], "perf_moe_qwen3_35a3_shared_5090.jsonl", "shared"),
+       step("ref_35a3_shared", "main", MOE_C, ["--run", "--impls", "torch_grouped_bf16_layer_shared,torch_smm_mxfp8_layer_shared"],
+            "ref_new_35a3_shared_5090.jsonl", "shared")]
     # both halves' max-autotune comparators, last
     + _torch_ma_5090("30a3") + _torch_ma_5090("35a3")
 )
@@ -140,22 +134,24 @@
     step("fso_30a3", "main", MOE_B, ["--run", "--impls", "fso_mxfp8_grouped,fso_mxfp8_layer"], "perf_moe_qwen3_30a3_b300.jsonl", "moe"),
     step("fso_35a3", "main", MOE_C, ["--run", "--impls", "fso_mxfp8_grouped,fso_mxfp8_layer"], "perf_moe_qwen3_35a3_b300.jsonl", "moe"),
     step("fso_35a3_shared", "main", MOE_C, ["--run", "--impls", "fso_mxfp8_layer_shared"], "perf_moe_qwen3_35a3_shared_b300.jsonl", "shared"),
-    # run_dense.sh: the dense tables (A, B, C, then the MLP block)
+    # run_dense.sh: the dense tables (A, B, C, then the MLP block; cuBLAS smm_mxfp8 enabled via expecttest overlay)
     _b300_dense["A"], _b300_dense["B"], _b300_dense["C"], _b300_dense["mlp"],
     # stage2/run_stage2.sh: the torch-native comparators of the routed layer and of the routed + shared block
     step("ref_30a3", "main", MOE_B, ["--run", "--impls", "torch_grouped_bf16_layer,torch_smm_mxfp8_layer"], "ref_new_30a3_b300.jsonl", "moe_ref"),
     step("ref_35a3", "main", MOE_C, ["--run", "--impls", "torch_grouped_bf16_layer,torch_smm_mxfp8_layer"], "ref_new_35a3_b300.jsonl", "moe_ref"),
-    # the sglang 0.5.20 Triton fused_experts layers (BF16 and w8a8 block FP8), the backend apex uses on this card with
-    # expert parallelism; the same env0520 venv (sglang 0.5.20), on the same card as the fso rows
-    step("sgl020_30a3", "main", MOE_B, ["--run", "--impls", "triton_bf16,triton_fp8b"], "ref_sgl020_30a3_b300.jsonl", "moe_ref"),
-    step("sgl020_35a3", "main", MOE_C, ["--run", "--impls", "triton_bf16,triton_fp8b"], "ref_sgl020_35a3_b300.jsonl", "moe_ref"),
-    # TensorRT-LLM's trtllm-gen block-FP8 fused MoE as FlashInfer 0.6.18 ships it
-    # (flashinfer.fused_moe.trtllm_fp8_block_scale_routed_moe), the op apex serves a block-FP8 MoE with on this card
-    # when fso is off; same env0520 venv, same card as the fso rows, routed layer only (the op has no shared expert)
-    step("trt_30a3", "main", MOE_B, ["--run", "--impls", "trtllm_gen_fp8b"], "ref_trt_30a3_b300.jsonl", "moe_ref"),
-    step("trt_35a3", "main", MOE_C, ["--run", "--impls", "trtllm_gen_fp8b"], "ref_trt_35a3_b300.jsonl", "moe_ref"),
     step("ref_35a3_shared", "main", MOE_C, ["--run", "--impls", "torch_grouped_bf16_layer_shared,torch_smm_mxfp8_layer_shared"],
          "ref_new_35a3_shared_b300.jsonl", "shared"),
+    # vLLM + FlashInfer comparators in /home/aniya/venvs/fso-vllm (env "vllm")
+    step("vllm_30a3", "vllm", MOE_B, ["--run", "--impls", "vllm_bf16,vllm_fp8b"], "ref_fix_30a3_vllm_b300.jsonl", "moe_ref"),
+    step("vllm_35a3", "vllm", MOE_C, ["--run", "--impls", "vllm_bf16,vllm_fp8b"], "ref_fix_35a3_vllm_b300.jsonl", "moe_ref"),
+    step("kern_vllm_30a3", "vllm", MOE_B, ["--run", "--impls", "vllm_triton_grouped_fp8b,vllm_triton_grouped_bf16", "--projs", "gate_up,down"],
+         "ref_kern_c1_vllm_30a3_b300.jsonl", "moe_kern"),
+    step("kern_vllm_35a3", "vllm", MOE_C, ["--run", "--impls", "vllm_triton_grouped_fp8b,vllm_triton_grouped_bf16", "--projs", "gate_up,down"],
+         "ref_kern_c1_vllm_35a3_b300.jsonl", "moe_kern"),
+    step("kern_fi_30a3", "vllm", MOE_B, ["--run", "--impls", "fi_cudnn_grouped_mxfp8,fi_cudnn_grouped_bf16", "--projs", "gate_up,down"],
+         "ref_kern_c1_fi_30a3_b300.jsonl", "moe_kern"),
+    step("kern_fi_35a3", "vllm", MOE_C, ["--run", "--impls", "fi_cudnn_grouped_mxfp8,fi_cudnn_grouped_bf16", "--projs", "gate_up,down"],
+         "ref_kern_c1_fi_35a3_b300.jsonl", "moe_kern"),
 ]
 
 # ----------------------------------------------------------------------------- Family A MLP-block comparators
@@ -173,8 +169,7 @@
 
 
 H200 += [mlp_ref("sgl", "main", "sgl_fp8b", "h200"), mlp_ref("cublas", "main", "cublas_fp8b", "h200")]
-RTX5090 += [mlp_ref("sgl", "sglang", "sgl_fp8b", "5090"), mlp_ref("vllm", "main", "vllm_fp8b", "5090")]
-B300 += [mlp_ref("sgl", "main", "sgl_fp8b", "b300")]
+B300 += [mlp_ref("vllm", "vllm", "vllm_fp8b", "b300")]
 
 
 # ----------------------------------------------------------------------------- serving-shaped cases (2026-10-10)
@@ -182,28 +177,30 @@
 # buckets and as one expert-parallel rank (issue #8 ask A). Per family and model: one step of fso rows,
 # perf_moe_qwen3_<fam>_<tag>_<dev>.jsonl, and one step per environment of the machine's block-FP8 comparators that
 # serve the family (serving_cases.DEVICE_COMPARATORS, na_reason), ref_[sgl020_]<tag>_<fam>_<dev>.jsonl, which
-# perf_report.py merges into ref_moe_qwen3_<fam>_<tag>_<dev>.jsonl. The sglang Triton comparator runs where the
-# uniform table's runs: the main environment on the H200 and the B300, the sglang one on the RTX 5090.
-def serving_steps(dev, fso_impl, sglang_env="main"):
+# perf_report.py merges into ref_moe_qwen3_<fam>_<tag>_<dev>.jsonl.
+def serving_steps(dev, fso_impl, sglang_env="main", comparators=None, cmp_env_map=None):
     out = []
+    cmps = serving_cases.DEVICE_COMPARATORS[dev] if comparators is None else comparators
+    env_map = cmp_env_map or {}
     for routing, tag in serving_cases.TAGS.items():
         args = ["--run", "--routing", routing] + (["--ep-size", str(serving_cases.EP_SIZE)] if routing == "ep" else [])
         for f, s in MOE.items():
             out.append(step(f"srv_{tag}_{f}", "main", s, args + ["--impls", fso_impl],
                             f"perf_moe_qwen3_{f}_{tag}_{dev}.jsonl", "serving"))
             by_env = {}
-            for c in serving_cases.DEVICE_COMPARATORS[dev]:
+            for c in cmps:
                 if serving_cases.na_reason(c, routing) is None:
-                    by_env.setdefault(sglang_env if c.startswith("triton") else "main", []).append(c)
+                    e_name = env_map.get(c, sglang_env if c.startswith("triton") else "main")
+                    by_env.setdefault(e_name, []).append(c)
             for env, impls in by_env.items():
-                sgl = env != "main"
+                sgl = env == "sglang"
                 out.append(step(f"srv_{tag}_ref{'_sgl' if sgl else ''}_{f}", env, s, args + ["--impls", ",".join(impls)],
                                 f"ref_{'sgl020_' if sgl else ''}{tag}_{f}_{dev}.jsonl", "serving"))
     return out
 
 
 H200 += serving_steps("h200", "fso_bsfp8_layer")
-RTX5090 += serving_steps("5090", "fso_mxfp8_layer", sglang_env="sglang")
-B300 += serving_steps("b300", "fso_mxfp8_layer")
+RTX5090 += serving_steps("5090", "fso_mxfp8_layer", comparators=())
+B300 += serving_steps("b300", "fso_mxfp8_layer", comparators=("vllm_fp8b",), cmp_env_map={"vllm_fp8b": "vllm"})
 
 SUITES = {"h200": H200, "5090": RTX5090, "b300": B300}
```

## 4. `bench/gemm/python/perf_report.py` (1-Line Missing `tests/baselines/` Guard)

- `cmd_diff()`: guard `os.listdir(d)` with `if os.path.isdir(d) else []` so `run_perf.py`'s post-step `perf_report.py diff --a baselines --b <run>/merged` exits `0` cleanly when `tests/baselines/` is absent in V2, while preserving full directory-to-directory `diff --a <run_030> --b <run_v2>`.

```diff
--- 0.3.0:bench/gemm/python/perf_report.py
+++ V2:bench/gemm/python/perf_report.py
@@ -319,7 +319,8 @@
 
 def cmd_diff(args):
     a_dirs, b_dirs = pass_dirs(args.a, args.device, args.sm), pass_dirs(args.b, args.device, args.sm)
-    names = sorted(set().union(*(os.listdir(d) for d in a_dirs)) & set().union(*(os.listdir(d) for d in b_dirs)))
+    names = sorted(set().union(*(os.listdir(d) if os.path.isdir(d) else [] for d in a_dirs))
+                   & set().union(*(os.listdir(d) if os.path.isdir(d) else [] for d in b_dirs)))
     names = [n for n in names if n.endswith(".jsonl") and (n.startswith("perf_") or n.startswith("gemm_") or n.startswith("ref_"))]
     if not names:
         print("no shared baseline-named files")
```

## 5. `bench/gemm/python/bench_issue12_dense.py` (4-Line `_sm100_route` Guard)

- `_sm100_route()`: catch `ImportError` on `0.3.0`-internal `fish_scales_ops.gemm.{_sm100_decode,_sm100_dsl,_sm100_smm}` modules and report `"v2_aot"` when running V2.

```diff
--- 0.3.0:bench/gemm/python/bench_issue12_dense.py
+++ V2:bench/gemm/python/bench_issue12_dense.py
@@ -334,7 +334,10 @@
     None outside its bands: the decode band M <= 64 and, from issue #12 P5, the
     narrow-N long-K band above it), cuBLAS scaled_mm, the cascade's wave rule,
     the CuTe-DSL tier, the C++ cascade."""
-    from fish_scales_ops.gemm import _sm100_decode, _sm100_dsl, _sm100_smm
+    try:
+        from fish_scales_ops.gemm import _sm100_decode, _sm100_dsl, _sm100_smm
+    except ImportError:
+        return "v2_aot"
     cfg = _sm100_decode.pick_config(m, n, k)
     if cfg is not None:
         tile, cluster, _swap, split_k = cfg
```

## 6. `bench/gemm/python/bench_qwen3_4b_mlp.py` (`Exclusive_Process` Subprocess `--probe` + `--skip-smm`)

- Parent process queries device metadata via short-lived `--probe` subprocess so B300 runs natively in `Exclusive_Process` (`compute_mode: null`, zero `sudo`), plus optional `--skip-smm` flag for FSO-only A/B runs (unused by `perf_suite.py`, where `smm_mxfp8` runs in full).

```diff
--- 0.3.0:bench/gemm/python/bench_qwen3_4b_mlp.py
+++ V2:bench/gemm/python/bench_qwen3_4b_mlp.py
@@ -213,7 +213,7 @@
     return max(2, min(256, int(math.ceil(mult * l2 / max(int(active_bytes), 1)))))
 
 
-def bench_one(M, N, K, sm_major, inject_outliers: bool = False):
+def bench_one(M, N, K, sm_major, inject_outliers: bool = False, skip_smm: bool = False):
     import fish_scales_ops as fso
     out = {"M": M, "N": N, "K": K}
     _clock_warm_spin()
@@ -288,7 +288,7 @@
     # raises CUBLAS_STATUS_NOT_SUPPORTED). Quantize via PyTorch's reference
     # to_mxfp + to_blocked (cuBLAS d-block-scaling layout); same numerical FP8
     # input as the FSO MXFP8 path so the comparison is purely kernel speed.
-    if sm_major in (10, 12):
+    if sm_major in (10, 12) and not skip_smm:
         try:
             from torch.testing._internal.common_quantized import to_mxfp, to_blocked
             from torch._C import _ScalingType as ST, _SwizzleType as SW
@@ -316,10 +316,26 @@
     return out
 
 
-def run_grid(out_path, inject_outliers: bool = False):
-    sm_major = torch.cuda.get_device_capability(0)[0]
-    sm_minor = torch.cuda.get_device_capability(0)[1]
-    name = torch.cuda.get_device_name(0)
+def _probe_device():
+    """Query CUDA device metadata in a short-lived subprocess so the parent
+    process never creates a CUDA context (required under Exclusive_Process)."""
+    proc = subprocess.run(
+        [sys.executable, os.path.abspath(__file__), "--probe"],
+        capture_output=True, text=True, timeout=120,
+    )
+    if proc.returncode != 0:
+        raise RuntimeError(f"device probe failed (rc={proc.returncode}): {(proc.stderr or '')[-500:]}")
+    line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), None)
+    if line is None:
+        raise RuntimeError(f"device probe produced no JSON: {(proc.stderr or '')[-500:]}")
+    return json.loads(line)
+
+
+def run_grid(out_path, inject_outliers: bool = False, skip_smm: bool = False):
+    probe = _probe_device()
+    sm_major = int(probe["sm_major"])
+    sm_minor = int(probe["sm_minor"])
+    name = probe["device"]
     cells = [(M, N, K, tag) for tag, N, K in SHAPES for M in M_GRID]
     if RUN_CUBIC:
         cells += [(S, S, S, "cubic") for S in CUBIC_GRID]
@@ -328,12 +344,17 @@
 
     t0 = time.time()
     env = os.environ.copy()
-    worker_argv = [sys.executable, __file__, "--worker"]
+    worker_argv = [sys.executable, os.path.abspath(__file__), "--worker"]
     if inject_outliers:
         worker_argv.append("--outliers")
+    if skip_smm:
+        worker_argv.append("--skip-smm")
+    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
     with open(out_path, "w") as f:
         f.write(json.dumps({"_device": name, "_sm": sm_major * 10 + sm_minor,
-                            "_family": FAMILY, "_outliers": inject_outliers}) + "\n")
+                            "_family": FAMILY, "_outliers": inject_outliers,
+                            "_fso_version": probe.get("fso_version"),
+                            "_fso_file": probe.get("fso_file")}) + "\n")
         for i, (M, N, K, tag) in enumerate(cells):
             try:
                 proc = subprocess.run(
@@ -510,6 +531,7 @@
 
 def main():
     p = argparse.ArgumentParser()
+    p.add_argument("--probe", action="store_true")
     p.add_argument("--worker", action="store_true")
     p.add_argument("--run", action="store_true", help="run grid")
     p.add_argument("--out", help="output jsonl (with --run)")
@@ -524,17 +546,31 @@
     p.add_argument("--Ms", type=str, default=None,
                    help="comma list of M values that replaces the M grid, e.g. 1,64 (with --run); "
                         "the cubic M=N=K cells are kept only where S is in the list")
+    p.add_argument("--skip-smm", action="store_true",
+                   help="skip cuBLAS torch scaled_mm (smm_mxfp8) column")
     args = p.parse_args()
     set_family(args.family)
     if args.Ms:
         set_m_grid([int(m) for m in args.Ms.split(",")])
 
+    if args.probe:
+        import fish_scales_ops as fso
+        cap = torch.cuda.get_device_capability(0)
+        sys.stdout.write(json.dumps({
+            "device": torch.cuda.get_device_name(0),
+            "sm_major": int(cap[0]),
+            "sm_minor": int(cap[1]),
+            "fso_version": getattr(fso, "__version__", None),
+            "fso_file": os.path.dirname(os.path.abspath(fso.__file__)),
+        }) + "\n")
+        return
+
     if args.worker:
         line = sys.stdin.read().strip().split()
         M, N, K = int(line[0]), int(line[1]), int(line[2])
         tag = line[3] if len(line) > 3 else None
         sm_major = torch.cuda.get_device_capability(0)[0]
-        res = bench_one(M, N, K, sm_major, inject_outliers=args.outliers)
+        res = bench_one(M, N, K, sm_major, inject_outliers=args.outliers, skip_smm=args.skip_smm)
         if tag is not None: res["tag"] = tag
         sys.stdout.write(json.dumps(res) + "\n")
         return
@@ -542,7 +578,7 @@
     if args.run:
         if not args.out:
             sys.exit("--out required with --run")
-        run_grid(args.out, inject_outliers=args.outliers)
+        run_grid(args.out, inject_outliers=args.outliers, skip_smm=args.skip_smm)
         return
 
     if args.format:
```

## 7. `bench/gemm/python/bench_qwen3_4b_mlp_forward.py` (`Exclusive_Process` Subprocess `--probe`)

- Parent process queries device metadata via short-lived `--probe` subprocess (with `try/except` around `import fish_scales_ops` so comparator-only `fso: false` environments work cleanly).

```diff
--- 0.3.0:bench/gemm/python/bench_qwen3_4b_mlp_forward.py
+++ V2:bench/gemm/python/bench_qwen3_4b_mlp_forward.py
@@ -724,25 +724,42 @@
     return None
 
 
+def _probe_device():
+    """Query CUDA device metadata in a short-lived subprocess so the parent
+    never initializes a CUDA context (required under Exclusive_Process)."""
+    import subprocess
+    proc = subprocess.run(
+        [sys.executable, os.path.abspath(__file__), "--probe"],
+        capture_output=True, text=True, timeout=120,
+    )
+    if proc.returncode != 0:
+        raise RuntimeError(f"device probe failed (rc={proc.returncode}): {(proc.stderr or '')[-500:]}")
+    line = next((l for l in reversed((proc.stdout or "").splitlines()) if l.startswith("{")), None)
+    if line is None:
+        raise RuntimeError(f"device probe produced no JSON: {(proc.stderr or '')[-500:]}")
+    return json.loads(line)
+
+
 def run_grid(out_path, dtypes=None):
     """One worker subprocess per M. A run of comparators only (every --dtypes name in CMP_DTYPES) records a
     worker that dies as an error cell of each dtype and goes on; a run with an fso dtype stops at it, as before."""
     import subprocess
-    sm_major = torch.cuda.get_device_capability(0)[0]
-    name = torch.cuda.get_device_name(0)
+    probe = _probe_device()
+    sm_cap = (int(probe["sm_major"]), int(probe["sm_minor"]))
+    name = probe["device"]
     if out_path:
         os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
         f = open(out_path, "w")
     else:
         f = sys.stdout
-    sm_cap = torch.cuda.get_device_capability(0)
-    meta = {"_device": name, "_sm": sm_cap[0] * 10 + sm_cap[1]}
+    meta = {"_device": name, "_sm": sm_cap[0] * 10 + sm_cap[1],
+            "_fso_version": probe.get("fso_version"), "_fso_file": probe.get("fso_file")}
     if dtypes:
-        meta.update(dtypes=list(dtypes), torch=torch.__version__)
+        meta.update(dtypes=list(dtypes), torch=probe.get("torch", torch.__version__))
     f.write(json.dumps(meta) + "\n")
     f.flush()
     strict = not dtypes or not set(dtypes) <= set(CMP_DTYPES)
-    worker = [sys.executable, __file__, "--worker"] + (["--dtypes", ",".join(dtypes)] if dtypes else [])
+    worker = [sys.executable, os.path.abspath(__file__), "--worker"] + (["--dtypes", ",".join(dtypes)] if dtypes else [])
 
     total = len(M_GRID)
     t_start = __import__("time").time()
@@ -832,6 +849,7 @@
 
 def main():
     p = argparse.ArgumentParser()
+    p.add_argument("--probe", action="store_true")
     p.add_argument("--worker", action="store_true")
     p.add_argument("--run", action="store_true")
     p.add_argument("--out")
@@ -852,6 +870,25 @@
     # and the sglang / deep_gemm imports shell out to `ninja` (bench_moe_qwen3_30a3.py does the same).
     os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
 
+    if args.probe:
+        fso_ver, fso_file = None, None
+        try:
+            import fish_scales_ops as fso
+            fso_ver = getattr(fso, "__version__", None)
+            fso_file = os.path.dirname(os.path.abspath(fso.__file__))
+        except Exception:
+            pass
+        cap = torch.cuda.get_device_capability(0)
+        sys.stdout.write(json.dumps({
+            "device": torch.cuda.get_device_name(0),
+            "sm_major": int(cap[0]),
+            "sm_minor": int(cap[1]),
+            "torch": str(torch.__version__),
+            "fso_version": fso_ver,
+            "fso_file": fso_file,
+        }) + "\n")
+        return
+
     if args.worker:
         M = int(sys.stdin.read().strip())
         rec = bench_worker(M, dtypes)
```

## 8. `bench/gemm/python/bench_moe_qwen3_30a3.py` (`Exclusive_Process` Subprocess `--probe` + `vllm_fp8b` Pure-PyTorch Fallback)

- Parent process queries device metadata, `fso_M()`, and `torch_impls_for_device()` via short-lived `--probe` subprocess (`Exclusive_Process` safe on B300).
- `vllm_fp8b` weight setup falls back to pure-PyTorch `128x128` block FP8 quantization (matching `block_quant_w` in the same file) when running inside a comparator-only (`fso: false`) environment.

```diff
--- 0.3.0:bench/gemm/python/bench_moe_qwen3_30a3.py
+++ V2:bench/gemm/python/bench_moe_qwen3_30a3.py
@@ -195,6 +195,9 @@
                         "torch_grouped_bf16_layer": 9}
 
 
+_PROBE_CACHE = None
+
+
 def torch_impls_for_device():
     """Which torch-native impls this device can run, without launching a kernel.
 
@@ -208,6 +211,8 @@
     at all (no CUDA device visible) no torch-native cell is generated, since
     no cell could run anyway.
     """
+    if _PROBE_CACHE is not None:
+        return tuple(_PROBE_CACHE["torch_impls"])
     try:
         import torch
         major = torch.cuda.get_device_capability(0)[0]
@@ -234,6 +239,8 @@
 def fso_M():
     """The masked-slab M grid for this device and model: every point whose one-call
     transient tensors fit next to the weights."""
+    if _PROBE_CACHE is not None:
+        return list(_PROBE_CACHE["fso_M"])
     grid = list(FSO_M_CAPPED)
     try:
         import torch
@@ -1497,16 +1504,25 @@
                     qc = None
                     cfgs = get_moe_configs(E, w2.shape[2], None, None)
                 else:
-                    import fish_scales_ops as fso   # only the block quantizer; the BF16 cell needs no fso
+                    try:
+                        import fish_scales_ops as _fso_q   # block quantizer when running in an fso environment
+                    except Exception:
+                        _fso_q = None
                     def _q(w):
                         Ecnt, N, K = w.shape
-                        wq = torch.empty_like(w, dtype=torch.float8_e4m3fn)
-                        ws = torch.empty(Ecnt, (N + 127) // 128, (K + 127) // 128,
-                                         device=w.device, dtype=torch.float32)
-                        for e in range(Ecnt):
-                            q, sc = fso.compat.quantize_128x128_fp8(w[e], use_ue8m0=False)
-                            wq[e].copy_(q); ws[e].copy_(sc)
-                        return wq, ws
+                        if _fso_q is not None:
+                            wq = torch.empty_like(w, dtype=torch.float8_e4m3fn)
+                            ws = torch.empty(Ecnt, (N + 127) // 128, (K + 127) // 128,
+                                             device=w.device, dtype=torch.float32)
+                            for e in range(Ecnt):
+                                q, sc = _fso_q.compat.quantize_128x128_fp8(w[e], use_ue8m0=False)
+                                wq[e].copy_(q); ws[e].copy_(sc)
+                            return wq, ws
+                        v = w.float().view(Ecnt, N // 128, 128, K // 128, 128)
+                        amax = v.abs().amax(dim=(2, 4), keepdim=True).clamp_min(1e-12)
+                        sc = amax / 448.0
+                        wq = (v / sc).clamp(-448.0, 448.0).view(Ecnt, N, K).to(torch.float8_e4m3fn).contiguous()
+                        return wq, sc.view(Ecnt, N // 128, K // 128).contiguous()
                     w13_fp8, w13_sf = _q(w13)
                     w2_fp8, w2_sf = _q(w2)
                     qc = fp8_w8a8_moe_quant_config(w1_scale=w13_sf, w2_scale=w2_sf,
@@ -1867,11 +1883,26 @@
     return row
 
 
+def _probe_device(args):
+    """Query device info, fso_M() and torch_impls_for_device() in a short-lived
+    subprocess so the parent never initializes a CUDA context (Exclusive_Process safe)."""
+    cmd = [sys.executable, os.path.abspath(__file__), "--probe", "--model", MODEL,
+           "--routing", args.routing, "--ep-size", str(args.ep_size)]
+    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
+    if p.returncode != 0:
+        raise RuntimeError(f"device probe failed (rc={p.returncode}): {(p.stderr or '')[-500:]}")
+    line = next((l for l in reversed((p.stdout or "").splitlines()) if l.startswith("{")), None)
+    if line is None:
+        raise RuntimeError(f"device probe produced no JSON: {(p.stderr or '')[-500:]}")
+    return json.loads(line)
+
+
 def run_all(args):
-    import torch
+    global _PROBE_CACHE
     routing = args.routing
     if routing == "ep":
         set_expert_parallel(args.ep_size)       # the fso grid is sized for the rank's experts
+    _PROBE_CACHE = _probe_device(args)
     cells = make_cells() if routing == "uniform" else make_serving_cells(args)
     if args.impls:
         keep = set(args.impls.split(","))
@@ -1904,8 +1935,10 @@
     meta = dict(kind="meta", protocol="cold-L2 weight rotation: R weight copies with R*active >= 2*L2 in one graph, us = replay/R",
                 model=MODEL, E=E_GLOBAL, topk=TOPK, hidden=HIDDEN,
                 inter=INTER, layers=LAYERS,
-                device=torch.cuda.get_device_name(0),
-                torch=torch.__version__)
+                device=_PROBE_CACHE["device"],
+                torch=_PROBE_CACHE["torch"],
+                fso_version=_PROBE_CACHE.get("fso_version"),
+                fso_file=_PROBE_CACHE.get("fso_file"))
     if routing != "uniform":
         meta.update(routing=routing, routing_tag=serving_cases.TAGS[routing])
         if routing == "skew":
@@ -1962,6 +1995,7 @@
 def main():
     ap = argparse.ArgumentParser()
     ap.add_argument("--run", action="store_true")
+    ap.add_argument("--probe", action="store_true")
     ap.add_argument("--worker", action="store_true")
     ap.add_argument("--cell", type=str, default=None)
     ap.add_argument("--out", type=str, default=None)
@@ -1993,6 +2027,29 @@
     # process what activation would have given it.
     os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
     set_model(args.model)
+    if args.probe:
+        import torch
+        if args.routing == "ep":
+            set_expert_parallel(args.ep_size)
+        cap = torch.cuda.get_device_capability(0)
+        fso_ver, fso_file = None, None
+        try:
+            import fish_scales_ops as fso
+            fso_ver = getattr(fso, "__version__", None)
+            fso_file = os.path.dirname(os.path.abspath(fso.__file__))
+        except Exception:
+            pass
+        sys.stdout.write(json.dumps({
+            "device": torch.cuda.get_device_name(0),
+            "sm_major": int(cap[0]),
+            "sm_minor": int(cap[1]),
+            "torch": str(torch.__version__),
+            "fso_M": fso_M(),
+            "torch_impls": list(torch_impls_for_device()),
+            "fso_version": fso_ver,
+            "fso_file": fso_file,
+        }) + "\n")
+        return
     if args.worker:
         run_worker(json.loads(args.cell))
     elif args.run:
```

## 9. `bench/env/h200.lock.json` vs `bench/env/h200.030_orig.lock.json`

- Live `aniya-dev` H200 (`GPU-5196f71e-adba-60e9-42b8-2b24cac33e76`, `/home/aniya/fso-work/h200_gpu.lock`, `clock_policy: natural` `15 MHz`, `jit_compiler_sm90_prefix: null`, `/home/aniya/venvs/fso-bench/bin/python` + `/home/aniya/fso-work/overlays/expecttest`).

```diff
--- 0.3.0:bench/env/h200.lock.json
+++ V2:bench/env/h200.lock.json
@@ -1,7 +1,7 @@
 {
   "schema": 1,
   "machine": "h200",
-  "host_pattern": "39-gcp-h200-2",
+  "host_pattern": "aniya-*",
   "sm": 90,
   "arch": "sm_90",
   "device_name": "NVIDIA H200",
@@ -10,24 +10,24 @@
     "select": {
       "by": "uuid",
       "uuids": [
-        "GPU-f04f899f-ca4e-0bb3-5701-c25637789af8"
+        "GPU-5196f71e-adba-60e9-42b8-2b24cac33e76"
       ]
     },
-    "lock_file": "/data/bench-runs/.h200_gpu7.lock",
+    "lock_file": "/home/aniya/fso-work/h200_gpu.lock",
     "l2_bytes": 62914560,
     "clock_policy": {
       "mode": "natural",
       "tolerance_mhz": 15,
-      "notes": "Datacenter card: natural clock, no lock (docs/perf/README.md section 5). There is no sudo on this box, so nothing is applied and any lock left by another session cannot be reset; the policy is verified by observation instead: a step whose busy samples, those free of power, thermal and slowdown limits, never reach the card's maximum SM clock is flagged in the manifest."
+      "notes": "Datacenter card: natural clock, no lock (docs/perf/V2_POINTWISE_CONTRACT.md Section 2). Verified by observation via the 200 ms nvidia-smi sampler."
     },
     "compute_mode": null
   },
-  "jit_compiler_sm90_prefix": "NVRTC 13.0 (",
+  "jit_compiler_sm90_prefix": null,
   "bench_env": {},
   "environments": {
     "main": {
-      "python": "/home/stone/venvs/apex-0520/bin/python",
-      "python_version": "3.12.3",
+      "python": "/home/aniya/venvs/fso-bench/bin/python",
+      "python_version": "3.12.16",
       "packages": {
         "torch": "2.13.0+cu130",
         "triton": "3.7.1",
@@ -40,29 +40,23 @@
         "nvidia-cutlass-dsl": "4.6.2",
         "numpy": "2.3.5",
         "nvidia-cublas": "13.1.1.3",
-        "nvidia-cuda-nvrtc": "13.0.88"
+        "nvidia-cuda-nvrtc": "13.0.88",
+        "expecttest": "0.3.0",
+        "apache-tvm-ffi": "0.1.11"
       },
       "env": {
-        "CUDA_HOME": "/usr/local/cuda-13.2",
-        "SGLANG_MOE_CONFIG_DIR": "/data/bench-runs/fso-harness/apex-moe-configs/cfed1d25"
+        "CUDA_HOME": "/usr/local/cuda-13.2"
       },
       "path_prepend": [],
-      "pythonpath_overlays": [],
+      "pythonpath_overlays": [
+        "/home/aniya/fso-work/overlays/expecttest"
+      ],
       "fso": true
     }
   },
   "notes": [
-    "Filled on 2026-10-01 from the machine itself (pip list of the interpreter, nvidia-smi).",
-    "Package keys are distribution names: deep_gemm is the sgl-deep-gemm distribution. Every package of the harness's list that the environment has installed is pinned, plus nvidia-cublas and nvidia-cuda-nvrtc (the cuBLAS and NVRTC builds torch loads); any change to one of them is drift.",
-    "The environment, the CUDA_HOME and the unset knobs are those of the chains that produced the 2026-10-01 tables: /data/bench-runs/fso_release_perf_20261001/h200/scripts/run_stage1.sh and /data/bench-runs/h200_moe_tables_20261001/scripts/run_chain.sh.",
-    "The sm_90 kernels are compiled by the NVRTC bundled with fish_scales_ops (since 9cf0a46), never by the copy torch loads. Since 2026-10-05 the bundled NVRTC is 13.0.88, the same version the torch 2.13.0+cu130 wheel depends on, so jit_compiler_sm90() must name NVRTC 13.0 and the bundled path.",
-    "2026-10-05: the card is GPU 0 (PCI 8F:00.0, GPU-e87af6ea), granted for the 0.2.0 tables measured from the release wheel. The card of the 2026-10-01 runs, GPU 6 (PCI CB:00.0, GPU-f7556d6e), has run another tenant's service since 2026-10-01, and the harness refuses a card with a compute process.",
-    "2026-10-12: the card is GPU 3 (PCI 97:00.0, GPU-9860e51e), granted for the 0.2.1 tables. GPU 0 runs another session's service, so every H200 table of 0.2.1, fso and comparators alike, is measured on GPU 3, and no table compares cells from two cards.",
-    "2026-11-04: the card is GPU 7 (PCI CC:00.0, GPU-f04f899f), granted for the 0.2.3 tables, with the lock file /data/bench-runs/.h200_gpu7.lock that the 0.2.3 round shares on this card. GPU 3 is not ours any more and has reported \"Unknown Error\" since 2026-11-03. 0.2.3 measures on GPU 7 only the tables whose machine code changed; every other H200 table, the comparator files among them, keeps the 0.2.1 numbers that were measured on GPU 3, and docs/perf/README.md names the card of every file. While a card of this host reports \"Unknown Error\", nvidia-smi -i <UUID> fails for every card and -i <PCI bus id> works.",
-    "2026-10-05: The sglang Triton comparators read their MoE tile configs from SGLANG_MOE_CONFIG_DIR, a pinned copy of apex's own config tree (apex-fish-inference cfed1d25, sglang_fish/sglang_fish/layers/moe/moe_runner/triton_utils/configs; 370 files, MANIFEST.md5 sha256 prefix 366a34a36d026df0), so the comparator column runs the configs apex serves with when it does not use fso. Each comparator row records the file sglang resolved for the gate_up and the down GEMM (moe_config)."
-  ],
-  "suite": {
-    "pythonpath_overlays": [],
-    "layer_ref": "/data/bench-runs/fso_release_0.2.0_20261001/h200/out_base.pt"
-  }
+    "Adapted from bench/env/h200.030_orig.lock.json for live host aniya-dev (GPU 0, UUID GPU-5196f71e-adba-60e9-42b8-2b24cac33e76).",
+    "Uses /home/aniya/venvs/fso-bench/bin/python + /home/aniya/fso-work/overlays/expecttest so ALL H200 comparators (sglang 0.5.20 Triton BF16/FP8-block, DeepGEMM 0.2.0+cu130 masked pipeline, FlashInfer 0.6.18, and cuBLAS block-FP8 scaled_mm) are enabled.",
+    "jit_compiler_sm90_prefix is null so both 0.3.0 (bundled NVRTC) and V2 0.4.0 (pure CuTe-DSL AOT) pass preflight under the same lock."
+  ]
 }
```

## 10. `bench/env/b300.lock.json` vs `bench/env/b300.030_orig.lock.json`

- Live `fish-dev-*` B300 (`index: 0`, `/home/locks/gpu.lock`, `clock_policy: natural` `15 MHz`, `compute_mode: null`, `FSO_BENCH_WARM_MS=300`, `main=/home/aniya/venvs/fso-extreme/bin/python` + `vllm=/home/aniya/venvs/fso-vllm/bin/python` + `/home/aniya/fso-work/overlays/expecttest`).

```diff
--- 0.3.0:bench/env/b300.lock.json
+++ V2:bench/env/b300.lock.json
@@ -11,18 +11,14 @@
       "by": "index",
       "index": 0
     },
-    "lock_file": "/home/fish-dev/bench-runs/.gpu.lock",
+    "lock_file": "/home/locks/gpu.lock",
     "l2_bytes": 132644864,
     "clock_policy": {
       "mode": "natural",
       "tolerance_mhz": 15,
-      "notes": "The pod cannot set a clock lock and never could; the datacenter-card policy is the natural clock in any case (docs/perf/README.md section 5). Verified by observation: a step whose busy samples, those free of power, thermal and slowdown limits, never reach the card's maximum SM clock is flagged in the manifest. FSO_BENCH_WARM_MS=300 settles the clock before every timed cell."
+      "notes": "Datacenter card: natural clock, no lock (docs/perf/V2_POINTWISE_CONTRACT.md Section 2). FSO_BENCH_WARM_MS=300 settles the clock before every timed cell."
     },
-    "compute_mode": {
-      "set": "DEFAULT",
-      "restore": true,
-      "sudo": true
-    }
+    "compute_mode": null
   },
   "jit_compiler_sm90_prefix": null,
   "bench_env": {
@@ -30,50 +26,65 @@
   },
   "environments": {
     "main": {
-      "python": "/home/fish-dev/bench-runs/drama_pcg_b300_2026-09-26/env0520/venv/bin/python",
-      "python_version": "3.12.13",
+      "python": "/home/aniya/venvs/fso-extreme/bin/python",
+      "python_version": "3.12.16",
       "packages": {
         "torch": "2.13.0+cu130",
         "triton": "3.7.1",
-        "sglang": "0.5.20",
-        "sglang-kernel": "0.4.7+cu130",
-        "sgl-deep-gemm": "0.2.0+cu130",
-        "flashinfer-python": "0.6.18",
         "nvidia-cudnn-cu13": "9.20.0.48",
-        "nvidia-cudnn-frontend": "1.30.0",
-        "nvidia-cutlass-dsl": "4.6.2",
-        "numpy": "2.3.5",
+        "nvidia-cutlass-dsl": "4.8.1",
+        "numpy": "2.5.5",
         "nvidia-cublas": "13.1.1.3",
         "nvidia-cuda-nvrtc": "13.0.88",
-        "expecttest": "0.3.0"
+        "expecttest": "0.3.0",
+        "apache-tvm-ffi": "0.1.16"
       },
       "env": {
-        "CUDA_HOME": "/home/fish-dev/workspace/cuda-13.0",
-        "LD_LIBRARY_PATH": "/home/fish-dev/workspace/cuda-13.0/lib64",
-        "SGLANG_MOE_CONFIG_DIR": "/home/fish-dev/bench-runs/fso-harness/apex-moe-configs/cfed1d25"
+        "CUDA_HOME": "/home/aniya/opt/cuda-13.0",
+        "LD_LIBRARY_PATH": "/home/aniya/opt/cuda-13.0/lib64"
       },
       "path_prepend": [
-        "/home/fish-dev/workspace/cuda-13.0/bin"
+        "/home/aniya/opt/cuda-13.0/bin"
       ],
       "pythonpath_overlays": [
-        "/home/fish-dev/bench-runs/fso-harness/overlays/expecttest"
+        "/home/aniya/fso-work/overlays/expecttest"
       ],
       "fso": true
+    },
+    "vllm": {
+      "python": "/home/aniya/venvs/fso-vllm/bin/python",
+      "python_version": "3.12.16",
+      "packages": {
+        "torch": "2.14.0",
+        "triton": "3.8.0",
+        "vllm": "0.34.0",
+        "flashinfer-python": "0.7.3",
+        "nvidia-cudnn-cu13": "9.24.0.43",
+        "nvidia-cudnn-frontend": "1.34.0",
+        "nvidia-cutlass-dsl": "4.8.0",
+        "numpy": "2.3.5",
+        "nvidia-cublas": "13.1.1.3",
+        "nvidia-cuda-nvrtc": "13.0.88",
+        "expecttest": "0.3.0",
+        "apache-tvm-ffi": "0.1.11"
+      },
+      "env": {
+        "CUDA_HOME": "/home/aniya/opt/cuda-13.0",
+        "LD_LIBRARY_PATH": "/home/aniya/opt/cuda-13.0/lib64"
+      },
+      "path_prepend": [
+        "/home/aniya/opt/cuda-13.0/bin"
+      ],
+      "pythonpath_overlays": [
+        "/home/aniya/fso-work/overlays/expecttest"
+      ],
+      "fso": false
     }
   },
   "notes": [
-    "Filled on 2026-10-01 from the pod itself (pip list of the interpreter, nvidia-smi).",
-    "The card is selected by index 0, the pod's only GPU, and checked by name: its UUID and PCI id change whenever the pod is rescheduled (06:00.0 and 66:00.0 on earlier days, 16:00.0 on 2026-10-01 evening). The harness pins CUDA_VISIBLE_DEVICES to the UUID it finds and records UUID and PCI id in the manifest.",
-    "2026-10-12: the pod was rescheduled overnight to a node with driver 595.91.07 (card PCI 86:00.0), and the main environment's interpreter now reads Python 3.12.15; every pinned package is unchanged. Every B300 table of 0.2.1 is measured on this node, fso and comparators alike.",
-    "2026-11-04: the pod was recreated on 2026-10-29 on node miku-b300-03, with a different card at the same PCI id 86:00.0 (GPU-b995ed8d). The venv's base interpreter, the pod image's /usr/local/bin/python3.12, reads 3.12.13 there, the version the venv was created with on 2026-09-26; the driver and every pinned package are unchanged. The 0.2.3 rows whose machine code changed are measured on this card; every other B300 table, the comparator files among them, keeps the 0.2.1 numbers of the card of 2026-10-12, and docs/perf/README.md names the card of every file.",
-    "Compute mode: DEFAULT for the run and the mode found before the run restored after it, as /data/bench-runs/fso_release_perf_20261001/b300/run_stage1.sh did (it found Exclusive_Process); when the card is already in Default mode the restore is a no-op.",
-    "The PYTHONPATH overlay holds only expecttest 0.3.0 (pip install --no-deps --target): env0520 lacks it, and torch.testing._internal imports it for the reference MXFP8 quantize of the dense bench's cuBLAS columns and of the torch scaled_grouped_mm comparators. The overlay lives in the 2026-10-01 run directory; the preflight checks that expecttest resolves to 0.3.0 through it, so a moved or deleted overlay is a refusal, not a silent loss of those columns.",
-    "Package keys are distribution names: deep_gemm is the sgl-deep-gemm distribution. Every package of the harness's list that the environment has installed is pinned (sglang, deep_gemm and FlashInfer are installed but no B300 table uses them), plus nvidia-cublas, nvidia-cuda-nvrtc and the expecttest overlay.",
-    "The sm tag is 100: the B300 is sm_103, built for the 10.0f family target, and its dense baselines are named gemm_sm100_*.",
-    "2026-10-05: The sglang Triton comparators read their MoE tile configs from SGLANG_MOE_CONFIG_DIR, a pinned copy of apex's own config tree (apex-fish-inference cfed1d25, sglang_fish/sglang_fish/layers/moe/moe_runner/triton_utils/configs; 370 files, MANIFEST.md5 sha256 prefix 366a34a36d026df0), so the comparator column runs the configs apex serves with when it does not use fso. Each comparator row records the file sglang resolved for the gate_up and the down GEMM (moe_config)."
-  ],
-  "suite": {
-    "pythonpath_overlays": [],
-    "layer_ref": "/home/fish-dev/bench-runs/moe_single_path_20260930/out_old.pt"
-  }
+    "Adapted from bench/env/b300.030_orig.lock.json for live B300 pod (fish-dev-*, /home/locks/gpu.lock).",
+    "compute_mode is null (no sudo required; bench scripts use subprocess --probe so parent never holds a CUDA context under Exclusive_Process).",
+    "main (/home/aniya/venvs/fso-extreme) runs all FSO tables plus Dense cuBLAS MXFP8 scaled_mm (smm) and MoE torch_grouped_bf16_layer / torch_smm_mxfp8_layer via the expecttest overlay.",
+    "vllm (/home/aniya/venvs/fso-vllm, fso=false) runs vLLM 0.34.0 (MoE fused_experts, grouped Triton, and Family A Fp8LinearMethod) and FlashInfer 0.7.3 cuDNN grouped GEMM comparators."
+  ]
 }
```

## 11. `bench/env/5090.lock.json` vs `bench/env/5090.030_orig.lock.json`

- Live `fish-dev-*` RTX 5090 card C1 (`GPU-0a650dbb-3964-10b0-58bf-fba5dd27aa95`, `/home/aniya/locks/5090/gpu-c1.lock`, **`clock_policy: {"mode": "natural", "tolerance_mhz": 60}`** — no `sudo` clock lock, `compute_mode: null`, `main=/home/aniya/venvs/fso-481/bin/python` + `/home/aniya/fso-work/overlays/expecttest`).

```diff
--- 0.3.0:bench/env/5090.lock.json
+++ V2:bench/env/5090.lock.json
@@ -13,14 +13,12 @@
         "GPU-0a650dbb-3964-10b0-58bf-fba5dd27aa95"
       ]
     },
-    "lock_file": "/mnt/shared/stone-bench-runs/.gpuc1.lock",
+    "lock_file": "/home/aniya/locks/5090/gpu-c1.lock",
     "l2_bytes": 100663296,
     "clock_policy": {
-      "mode": "locked",
-      "mhz": 2407,
-      "tolerance_mhz": 30,
-      "sudo": true,
-      "notes": "Gaming card: locked at its no-boost frequency for the run with 'sudo -n nvidia-smi -i 00000000:C1:00.0 -lgc 2407' (the card then reads 2400 MHz, also at idle) and released with '-rgc' when the run ends."
+      "mode": "natural",
+      "tolerance_mhz": 60,
+      "notes": "RTX 5090 card C1: natural clock policy (no sudo nvidia-smi -lgc clock lock; noise controlled via ~/bin/gpulock + interleaved ABBA + 200 ms clock sampling, per docs/perf/V2_POINTWISE_CONTRACT.md Section 2)."
     },
     "compute_mode": null
   },
@@ -28,93 +26,32 @@
   "bench_env": {},
   "environments": {
     "main": {
-      "python": "/home/fish-dev/workspace/.venv-sgl/bin/python",
+      "python": "/home/aniya/venvs/fso-481/bin/python",
       "python_version": "3.12.15",
       "packages": {
         "torch": "2.13.0+cu130",
         "triton": "3.7.1",
         "nvidia-cudnn-cu13": "9.20.0.48",
-        "nvidia-cutlass-dsl": "4.6.2",
-        "numpy": "2.3.5",
+        "nvidia-cutlass-dsl": "4.8.1",
+        "numpy": "2.5.5",
         "nvidia-cublas": "13.1.1.3",
         "nvidia-cuda-nvrtc": "13.0.88",
-        "expecttest": "0.3.0"
+        "expecttest": "0.3.0",
+        "apache-tvm-ffi": "0.1.16"
       },
       "env": {
-        "CUDA_HOME": "/home/fish-dev/workspace/cuda-13.0",
-        "LD_LIBRARY_PATH": "/home/fish-dev/workspace/cuda-13.0/lib64",
         "FLASHINFER_CUDA_ARCH_LIST": "12.0a"
       },
-      "path_prepend": [
-        "/home/fish-dev/workspace/cuda-13.0/bin"
+      "path_prepend": [],
+      "pythonpath_overlays": [
+        "/home/aniya/fso-work/overlays/expecttest"
       ],
-      "pythonpath_overlays": [],
-      "fso": true
-    },
-    "sglang": {
-      "python": "/home/stone/workspace/standalone/.venv-sglang/bin/python",
-      "python_version": "3.12.3",
-      "packages": {
-        "torch": "2.13.0+cu130",
-        "triton": "3.7.1",
-        "sglang": "0.5.20",
-        "sglang-kernel": "0.4.7",
-        "sgl-deep-gemm": "0.2.0",
-        "flashinfer-python": "0.6.18",
-        "nvidia-cudnn-cu13": "9.20.0.48",
-        "nvidia-cudnn-frontend": "1.30.0",
-        "nvidia-cutlass-dsl": "4.6.2",
-        "numpy": "2.3.5",
-        "nvidia-cublas": "13.1.1.3",
-        "nvidia-cuda-nvrtc": "13.0.88"
-      },
-      "env": {
-        "CUDA_HOME": "/home/stone/workspace/cuda-13.0",
-        "LD_LIBRARY_PATH": "/home/stone/workspace/cuda-13.0/lib64",
-        "FLASHINFER_CUDA_ARCH_LIST": "12.0a"
-      },
-      "path_prepend": [
-        "/home/stone/workspace/cuda-13.0/bin"
-      ],
-      "pythonpath_overlays": [],
-      "fso": true
-    },
-    "fi": {
-      "python": "/home/stone/workspace/standalone/.venv-fi/bin/python",
-      "python_version": "3.12.3",
-      "packages": {
-        "torch": "2.13.0+cu130",
-        "triton": "3.7.1",
-        "flashinfer-python": "0.6.18",
-        "nvidia-cudnn-cu13": "9.26.0.51",
-        "nvidia-cudnn-frontend": "1.30.0",
-        "nvidia-cutlass-dsl": "4.8.0",
-        "numpy": "2.5.3",
-        "nvidia-cublas": "13.1.1.3",
-        "nvidia-cuda-nvrtc": "13.0.88"
-      },
-      "env": {
-        "CUDA_HOME": "/home/stone/workspace/cuda-13.0",
-        "LD_LIBRARY_PATH": "/home/stone/workspace/cuda-13.0/lib64",
-        "FLASHINFER_CUDA_ARCH_LIST": "12.0a"
-      },
-      "path_prepend": [
-        "/home/stone/workspace/cuda-13.0/bin"
-      ],
-      "pythonpath_overlays": [],
       "fso": true
     }
   },
   "notes": [
-    "2026-11-05: the RTX 5090 is card C1 (PCI 00000000:C1:00.0) of the fish-dev pod on the 5090 cluster (the host of the 0.2.2 tables, gpu5090-03 card 21, is no longer used). Filled from the pod itself (pip metadata of the interpreter, nvidia-smi). The card lock is /mnt/shared/stone-bench-runs/.gpuc1.lock; a caller takes its C1 turn first (fso_c1_turn/fifo_wait.sh and c1_turn.sh), and run_perf.py then takes the lock itself.",
-    "Only the fso environment exists on the pod: /home/fish-dev/workspace/.venv-sgl (no vLLM, no FlashInfer). The comparator environments 'sglang' and 'fi', and the vLLM / FlashInfer comparators of 'main', are not installed here: their entries below describe the interpreters of gpu5090-03, and the comparator tables keep the numbers measured there (0.2.2). The fso steps run in 'main'.",
-    "The cards of the pod run in Default compute mode; the harness leaves it as it finds it (compute_mode null).",
-    "Package keys are distribution names; nvidia-cublas, nvidia-cuda-nvrtc and expecttest (the dense bench's cuBLAS MXFP8 columns import torch.testing._internal) are pinned with the harness's list."
-  ],
-  "suite": {
-    "pythonpath_overlays": [
-      "/mnt/shared/stone-bench-runs/fso_issue12_20261028/runs/REL023/overlays/pytest"
-    ],
-    "layer_ref": "/mnt/shared/stone-bench-runs/fso_issue12_20261028/runs/REL023/suite/ref022_layer_outputs.pt"
-  }
+    "Adapted from bench/env/5090.030_orig.lock.json for live RTX 5090 pod (fish-dev-*, card C1 UUID GPU-0a650dbb-3964-10b0-58bf-fba5dd27aa95, /home/aniya/locks/5090/gpu-c1.lock).",
+    "clock_policy is natural (tolerance_mhz 60) with no sudo clock lock.",
+    "Uses /home/aniya/venvs/fso-481/bin/python + /home/aniya/fso-work/overlays/expecttest, enabling Dense cuBLAS MXFP8 scaled_mm (smm) and MoE torch_grouped_bf16_layer / torch_smm_mxfp8_layer (eager, compiled, shared, and max-autotune) comparators."
+  ]
 }
```

## 12. Attention Benchmarks (`bench/attention/`)

- **Official `0.3.0` scripts preserved verbatim**:
  - `bench/attention/bench_qwen3_llama3_030.py` (SHA256 `4cd7f61d5f20f320091ac7c56a3e99c8f74df16224171f759d423b429247cfdf`)
  - `bench/attention/bench_extend_vs_flashinfer_030.py` (SHA256 `33559255db7d3cc28ffc400d17f58bef26147d2010fdfbeb58afc8345db11aca`)
- **Dual-mode entrypoints (`--cold-l2` default + `--official-030` delegation)**:
  - `bench/attention/bench_qwen3_llama3.py` and `bench/attention/bench_extend_vs_flashinfer.py` default to `--cold-l2` (Stage 0 Contract Supplement: Cold-L2 `R * total_io_bytes >= 3 * L2` KV+Q+O rotation, multi-call CUDA Graph with post-capture mutation verification, separate fresh Eager plan, same-session `copy_floor_gbps` / empty-graph launch floor / nominal boost `mfu_boost_pct`, and subprocess per-shape isolation).
  - Passing `--official-030` strips `--official-030`/`--cold-l2` from `sys.argv` and delegates directly via `runpy.run_path(..., run_name="__main__")` to the verbatim `*_030.py` script.
- **Contract Supplement & ABBA Harness Additions (V2-new files under `bench/`)**:
  - `bench/_bench_common.py`, `bench/bench_abba_cliffs.py`, `bench/bench_cupti_breakdown.py`, `bench/bench_quant_v1.py`, `bench/attention/bench_decode_table_5090.py`, `bench/verify_parity_030_vs_v2.py`, `bench/run_v1_ab_suite.py`, `bench/generate_v1_ab_report.py`.
