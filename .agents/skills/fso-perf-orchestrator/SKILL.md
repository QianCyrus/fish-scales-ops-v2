---
name: fso-perf-orchestrator
description: >-
  Use this skill whenever orchestrating fish-scales-ops V2 performance optimization,
  benchmark baseline runs, or multi-agent kernel remediation across H200 (sm_90a),
  B300 (sm_103/sm_100f), and RTX 5090 (sm_120a). Enforces the frozen master contract,
  per-agent git branch + worktree isolation, per-card GPU serialization locks,
  dedicated fresh reviewer subagents per completed branch, and active Coordinator monitoring.
---

# FSO V2 Multi-Agent Performance Orchestrator Skill

This skill defines the mandatory operating procedure for the **Main Coordinator Agent** and all spawned Author/Reviewer subagents during `fish-scales-ops` V2 performance optimization.

## 1. Frozen Reference Specification (Immutable)

- **Single Source of Truth**: `docs/perf/V2_POINTWISE_CONTRACT.md` on the integration branch (`perf/v2-pointwise-regression-fix`) and all child worktrees.
- **Immutability Rule**: Set `chmod 444 docs/perf/V2_POINTWISE_CONTRACT.md` in every worktree. **No agent may ever edit, overwrite, or delete `docs/perf/V2_POINTWISE_CONTRACT.md`.**
- Every task directory `runs/perf/<task>/contract.md` references `docs/perf/V2_POINTWISE_CONTRACT.md`.

## 2. Role Separation

1. **Main Coordinator Agent (You)**:
   - **Responsibilities**: Architecture governance, worktree/branch lifecycle management, GPU lock serialization, active subagent monitoring, spawning a fresh Reviewer subagent for each completed Author branch, and merging `BRANCH_APPROVED` branches cleanly into `perf/v2-pointwise-regression-fix`.
   - **Prohibition**: Never modify files inside the main workspace `/home/aniya/fish-scales-ops-v2` (must stay clean on `main`). Never run two AOT builds in the same directory.
   - **Active Monitoring**: Always keep a 90–150s `schedule` watchdog (`TimerCondition: 'any'`) active whenever subagents or background tasks are running; check `manage_subagents(Action="list")` and transcript tails proactively on wakeup.
2. **Branch Author Subagents (`fso_branch_author`)**:
   - Assigned **one dedicated git branch** (`perf/<slug>` or `fix/<slug>`) and **one dedicated git worktree** `/home/aniya/fso-work/<slug>` (plus isolated remote directory `~/fso-work/<slug>/` on `b300` or `5090` when running remote GPU checks).
   - File scopes across concurrent author branches MUST be disjoint so parallel branches do not collide.
   - Runs offline CPU-only AOT builds (`CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch <arch> --jobs 12`) and all **7 CPU CI Gates** (`CUDA_VISIBLE_DEVICES="" python3 build/gates.py`) inside its own worktree before requesting GPU measurement or review.
3. **Fresh Branch Reviewer Subagents (`fso_branch_reviewer`)**:
   - Whenever ANY `fso_branch_author` finishes a branch, retire/close that author and invoke a **brand-new** read-only `fso_branch_reviewer` instance (`EnableWriteTools=False`) dedicated strictly to that single branch/worktree.
   - Never reuse a reviewer across unrelated branches.

## 3. Step-by-Step Lifecycle for Every Branch

### Step A — Branch & Worktree Provisioning (Coordinator)
```bash
git -C /home/aniya/fish-scales-ops-v2 worktree add -b <branch_name> /home/aniya/fso-work/<slug> perf/v2-pointwise-regression-fix
chmod 444 /home/aniya/fso-work/<slug>/docs/perf/V2_POINTWISE_CONTRACT.md
```

### Step B — Authoring & 7-Gate CPU Verification (`fso_branch_author`)
1. Read `docs/perf/V2_POINTWISE_CONTRACT.md` (read-only).
2. Write `runs/perf/<task>/contract.md` referencing `docs/perf/V2_POINTWISE_CONTRACT.md` and stating target points + theoretical roofline floor.
3. Implement strictly within architecture rules:
   - Pure CuTe-DSL AOT under `kernels/{sm90,sm100,sm120}/`, registered in `build/manifest_*.py`, routed in `_ops/<family>/<arch>.py`.
   - Thresholds in `tuned/<arch>.json` (never in `_core/routing.py`).
   - Zero `torch.ops` schema / public API / `contracts/0.3.0/` changes; zero C++ `_C` restoration.
4. Compile AOT `.so` with `CUDA_VISIBLE_DEVICES=""` inside `/home/aniya/fso-work/<slug>` and run `CUDA_VISIBLE_DEVICES="" python3 build/gates.py` (all 7/7 Gates MUST pass: `STACK=0, LOCAL=0, REG<=cap`, 0 dead cubins).

### Step C — Serialized Per-Card GPU Verification (Parity + ABBA)
No performance candidate may be accepted until the Stage 0 official `0.3.0` `run_perf.py` + Cold-L2/ABBA harness branch (`perf/stage0-official-harness`) is reviewed and baseline measurements complete. Every GPU job (timing, parity, `ncu`, `nsys`) MUST hold the card's exclusive lock:
- **H200 (local)**:
  ```bash
  flock /home/aniya/fso-work/h200_gpu.lock bash -c '
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && <cmd>
  '
  ```
- **B300 (`ssh b300`, synced to `~/fso-work/<slug>/`)**:
  ```bash
  ssh b300 "flock /home/locks/gpu.lock bash -c 'cd ~/fso-work/<slug> && <cmd>'"
  ```
- **RTX 5090 (`ssh 5090`, synced to `~/fso-work/<slug>/`, `clock_policy: natural`)**:
  ```bash
  ssh 5090 "~/bin/gpulock '<slug>: <task>' --gpus 2 -- bash -c 'cd ~/fso-work/<slug> && <cmd>'"
  ```

### Step D — Fresh Independent Review (`fso_branch_reviewer`)
Spawn a brand-new `fso_branch_reviewer` to verify all 6 mandatory gates:
1. `git -C /home/aniya/fso-work/<slug> diff perf/v2-pointwise-regression-fix -- docs/perf/V2_POINTWISE_CONTRACT.md` is **EMPTY**.
2. Zero modifications to `contracts/0.3.0/`, public API signatures, `torch.ops` schemas, or `_core/routing.py` threshold AST rules.
3. 100% pure CuTe-DSL AOT (no CUTLASS C++ `_C` fallback) and 7/7 `build/gates.py` pass (`STACK=0, LOCAL=0`).
4. Correctness parity (`verify_parity_030_vs_v2.py`) 100% PASS (`0` NaN/Inf).
5. Interleaved ABBA + Roofline acceptance criteria met per Section 1 of `docs/perf/V2_POINTWISE_CONTRACT.md` (using nominal `mfu_boost_pct` / `>=95%` comparator best for compute-bound, `85%..100%` `copy_floor_gbps` for memory-bound, `<= empty_graph_floor_us + 1.0 µs` for launch-bound, and Eager `<= 0.3.0`; `mfu_live_pct` diagnostic only), logged under `runs/perf/<task>/`.
6. Verdict MUST end with explicit `BRANCH_APPROVED` or `CHANGES_REQUESTED`.

### Step E — Clean Integration (Coordinator)
Only after `BRANCH_APPROVED`: commit on `<branch_name>`, merge into `perf/v2-pointwise-regression-fix` inside a dedicated integration worktree, re-verify `docs/perf/V2_POINTWISE_CONTRACT.md` SHA256 is unchanged, and retire the completed branch's subagents.
