# Master Performance Optimization & Acceptance Contract (`perf/v2-pointwise-regression-fix`)

This document is the single, version-controlled source of truth for acceptance criteria, roofline metrics, architecture constraints, workspace isolation, and GPU locking on branch `perf/v2-pointwise-regression-fix`. Every task contract under `runs/perf/<task>/contract.md` MUST reference this file.

## 1. Pointwise Acceptance Criteria (NO Geomean Masking)

1. **Strict Pointwise Parity vs `0.3.0`**:
   - For **every GPU card** (H200 `sm_90a`, B300 `sm_103`, RTX 5090 `sm_120a`), **every operator**, and **every workload/shape**, V2 Cold-L2 latency MUST satisfy `T(V2) <= T(0.3.0)`.
   - Measurements MUST use interleaved **ABBA** (`bench_abba` / subprocess-isolated ABBA) on the exact same GPU.
   - A gap within `±2%` with overlapping confidence intervals counts as **TIE** **ONLY IF** that point already achieves **`>= 90%` of its acceptance Roofline**. Otherwise, it is **FAIL**.

2. **Per-Point Acceptance Roofline Targets**:
   - **Memory-bound** (quantization, router, decode attention, small/mid-M GEMM, MoE decode):
     - Effective Cold-L2 bandwidth **`>= 85%`** of same-session `measure_copy_floor_gbps()`.
     - Strictly **`<= 100%`** of copy floor; any row reporting effective bandwidth `> 100%` of copy floor is physically invalid (L2-hot leak) and MUST be rejected from the report.
   - **Compute-bound** (large-M GEMM, prefill/extend attention, MoE prefill):
     - Acceptance MUST use **nominal/datasheet peak `mfu_boost_pct` (`>= 75%`)** OR **`>= 95%` of same-session `cuBLASLt` / `DeepGEMM` best on the same shape** (whichever standard is finalized for the workload family).
     - **`mfu_live_pct` and `live_sm_mhz` MUST NOT be used for acceptance** (higher-power kernels throttle SM clocks, artificially inflating `mfu_live_pct`); both are reported strictly as **diagnostic telemetry**.
   - **Launch-bound small-M**:
     - Latency **`<= empty_graph_back_to_back_floor_us + 1.0 µs`**.
   - Any point failing its roofline target MUST include `ncu`/`nsys` (or CUPTI/SASS when container driver blocks host `nsys`) bottleneck evidence proving the hardware limiter.

3. **Eager Mode Requirement**:
   - Hot paths including RTX 5090 Decode Attention in **Eager mode** MUST also satisfy `T_eager(V2) <= T_eager(0.3.0)`.

4. **Correctness & Parity**:
   - 100% parity PASS vs `0.3.0` re-run using the current `verify_parity_030_vs_v2.py` script, including dedicated `composite_chains` parity checks (Audio Tower 32L & Qwen3.5-35B-A3B 40L), with zero NaN/Inf.

## 2. Strict Architecture Constraints (NON-NEGOTIABLE)

- **Frozen Public Surface (Gates 1 & 2)**: Zero additions or modifications to `torch.ops` schemas, public API signatures/defaults, or `contracts/0.3.0/`.
- **Pure CuTe-DSL AOT Only**: All kernel modifications/additions MUST be authored in pure Python CuTe-DSL under `kernels/<arch>/`, compiled offline on CPU via `build/aot_build.py`, registered in `build/manifest_*.py`, and dispatched via `_ops/<family>/<arch>.py`.
  - **Explicit rule for `fso_q_2b proj1` (`sm_120a`)**: MUST be fixed purely in CuTe-DSL AOT (e.g., CuTe-DSL small-M/quant-out kernel or tiling/scheduling rewrite inspired by 0.3.0), **NEVER** by restoring 0.3.0's CUTLASS C++ `_C` path.
- **Externalized Routing Policies (Gates 4 & 5)**: Routing thresholds live strictly in `tuned/<arch>.json`; zero hard-coded shape-threshold cascades in `_core/routing.py`.
- **Zero Spills & Zero Dead Cubins (Gates 6 & 7)**: Every shipped kernel MUST pass `STACK=0, LOCAL=0, REG <= cap`, pairwise cubin SHA256 uniqueness, `sm_90a` SASS stage-release checks, and 0 unreachable cubins. All **7 / 7 Gates** (`build/gates.py`) MUST pass.
- **Separate Hygiene Commit for Pre-Existing Gate 6 Bug**: Fixing the pre-existing `moe_topk_from_logits_u16_reg256_sm90` `STACK=8` violation MUST be landed in its own standalone commit, strictly separated from performance commits.

## 3. Workspace Isolation & GPU Serialization Protocol

1. **Isolated Git Worktrees & Remote Directories**:
   - Main workspace `/home/aniya/fish-scales-ops-v2` remains on `main` and is **NOT** modified by parallel agents.
   - Each agent works exclusively inside its own git worktree `/home/aniya/fso-work/<agent>` (local) and `~/fso-work/<agent>/` (on `b300` and `5090`).
   - **Never** run two AOT builds concurrently in the same directory (CuTe-DSL 4.8.1 writes intermediate artifacts to CWD and `_lib/*.so` would collide).
   - Code review also executes directly against each agent's isolated worktree.

2. **Strict Per-Card GPU Locking (Applies to ALL Timing, Parity, `ncu`, `nsys`)**:
   - **B300**: `flock /home/locks/gpu.lock -- <cmd>`
   - **RTX 5090**: `~/bin/gpulock "<agent>: <task>" --gpus <idx> -- <cmd>`
   - **H200 (local)**: `flock /home/aniya/fso-work/h200_gpu.lock -- <cmd>` AND pre-flight check verifying `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader` is empty.
   - Any measurement taken while another compute or profiling job runs on the same GPU is **invalid** and MUST be discarded and re-run.

3. **One Candidate at a Time (`runs/perf/<task>/`)**:
   - Every fix proceeds strictly as: `contract.md` (referencing `docs/perf/V2_POINTWISE_CONTRACT.md`) → Baseline & Roofline → Implementation → 7 Gates → Correctness → ABBA Measurement → Independent Audit → Accept/Reject.
   - **Strict Ordering Gate**: Until `bench_author`'s updated measurement harness passes independent review AND clean baseline parity + 3-round ABBA cliff confirmation are complete, analysts ONLY perform read-only root-cause analysis and ZERO fixes are accepted.

## 4. Verified `0.3.0` Source & Compiled Binary Provenance

- **H200 (`/home/aniya/fish-scales-ops`)**:
  - git commit: `a2f23342919254b661556c9f379e76dbce4aea29`
  - `_C.cpython-312-x86_64-linux-gnu.so` SHA256: `1dd3ea26b8d41c2c87cfaa4ce5cd5dd7cd284fdc804d3a91777fe38432b4593d`
  - `_nvrtc/libnvrtc.so.13` SHA256: `a49e67e8e74590f1e98de55c39c6287efd3f59e3c3797464d7bbe0fe01349b11`
  - `_nvrtc/libnvrtc-builtins.so.13.0` SHA256: `91dcd944d01da9c0f08fff5d779db136a47f6d62bdb63bae900d2f481e92c3a2`
  - `build_info`: `{'source_build': True, 'version': '0.3.0', 'torch': '2.13.0+cu130'}`
- **B300 (`~/fish-scales-ops`)**:
  - git commit: `a2f23342919254b661556c9f379e76dbce4aea29`
  - `_C.cpython-312-x86_64-linux-gnu.so` SHA256: `fd62638407318cf0c035e2a9de92b75acecc2404b74191af96621c2688e0f2a2`
  - `build_info`: `{'source_build': True, 'version': '0.3.0', 'torch': '2.13.0+cu130'}`
- **RTX 5090 (`~/fso-030-kit`)**:
  - source tree (`csrc/` + `python/fish_scales_ops/`, excluding H200-only `_nvrtc/`): **100% SHA256-identical** to `a2f23342919254b661556c9f379e76dbce4aea29`
  - `_C.cpython-312-x86_64-linux-gnu.so` SHA256: `fddf00e85bb82c2c9e2ede1c61536949fd28272c968d38caafc0d57630845ee8`
  - `build_info`: `{'source_build': True, 'version': '0.3.0', 'torch': '2.13.0+cu130'}`
