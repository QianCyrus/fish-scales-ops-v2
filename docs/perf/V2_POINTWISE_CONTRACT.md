# fish-scales-ops V2 — Master Optimization Plan, Frozen Contract & Root-Cause Reference

> [!IMPORTANT]
> **IMMUTABLE REFERENCE SPECIFICATION (`DO NOT MODIFY`)**: This is the single authoritative contract, root-cause inventory, benchmark protocol, and execution plan for `perf/v2-pointwise-regression-fix`. No authoring agent or commit may alter this file (`chmod 444`; every Reviewer Agent MUST verify `git diff <base>..HEAD -- docs/perf/V2_POINTWISE_CONTRACT.md` is empty).

---

## 1. Pointwise Acceptance Criteria (Zero Geomean Masking)

1. **Strict Pointwise Parity vs `0.3.0`**:
   - Across **every card** (H200 `sm_90a`, B300 `sm_103`, RTX 5090 `sm_120a`), **every operator**, and **every workload/shape**, V2 Cold-L2 latency MUST satisfy `T(V2) <= T(0.3.0)`.
   - Measured via interleaved **ABBA** (`bench_abba` / subprocess-isolated ABBA) on the same card.
   - Within `±2%` with overlapping 95% confidence intervals counts as **TIE** **ONLY IF** that point already reaches **`>= 90%` of its acceptance Roofline**; otherwise **FAIL**.

2. **Per-Point Acceptance Roofline Targets**:
   - **Memory-bound** (quantization, router, decode attention, small/mid-M GEMM, MoE decode):
     - Effective Cold-L2 bandwidth **`>= 85%`** of same-session `measure_copy_floor_gbps()` and strictly **`<= 100%`** of copy floor (any row `> 100%` copy floor is an L2-hot leak and rejected).
   - **Compute-bound** (large-M GEMM, prefill/extend attention, MoE prefill):
     - Acceptance uses **nominal/datasheet peak `mfu_boost_pct >= 75%`** OR **`>= 95%` of same-session comparator best** (`cuBLAS scaled_mm` / `DeepGEMM` / `FlashInfer` / `sglang Triton`).
     - **`mfu_live_pct` and `live_sm_mhz` MUST NEVER be used for acceptance** (higher power lowers SM clocks and inflates `mfu_live_pct`); both are diagnostic telemetry only.
   - **Launch-bound small-M**:
     - Latency **`<= empty_graph_back_to_back_floor_us + 1.0 µs`**.
   - Unmet points MUST attach `ncu` / `nsys` (or CUPTI / SASS when container driver blocks `nsys`) bottleneck evidence.

3. **Eager Mode Requirement**:
   - Hot paths including RTX 5090 Decode & Paged Attention in **Eager mode** MUST satisfy `T_eager(V2) <= T_eager(0.3.0)`.

4. **Correctness & Parity**:
   - 100% PASS vs `0.3.0` re-run with current `verify_parity_030_vs_v2.py`, including dedicated `composite_chains` parity (Audio Tower 32L & Qwen3.5-35B-A3B 40L), `0` NaN/Inf.

---

## 2. Official `0.3.0` Benchmark Alignment & Supplement Protocol

1. **Primary Suite — Official `0.3.0` `bench/run_perf.py` + `perf_suite.py` + `perf_report.py`**:
   - Adopt `0.3.0` (`a2f23342`) official `bench/run_perf.py`, `bench/perf_suite.py`, and `bench/gemm/python/perf_report.py` with `--fso-path` for both `0.3.0` and `V2`.
   - **All Comparators Enabled**: Use `/home/aniya/fso-work/overlays/expecttest` (`expecttest==0.3.0`) on all 3 hosts and `~/venvs/fso-bench` on H200 / `~/venvs/fso-extreme` (+ `fso-vllm`) on B300 / `~/venvs/fso-481` on RTX 5090 so `cuBLAS scaled_mm (smm)`, `DeepGEMM`, `FlashInfer`, `sglang Triton`, and `torch_smm` comparators are enabled.
   - **Clock Policy**: H200 `natural`, B300 `natural` (`FSO_BENCH_WARM_MS=300`), RTX 5090 **`natural`** (no `sudo nvidia-smi -lgc 2407` required; noise controlled via `gpulock` + interleaved ABBA + 200 ms clock sampling).
   - Every compatibility edit relative to `0.3.0` official scripts (e.g., 5-line `_sm100_route` guard in `bench_issue12_dense.py` and `aniya` lock files) MUST be isolated and audited explicitly.

2. **Contract Supplement Tables (Separate from Official Raw Tables)**:
   - **Cold-L2 Attention** (`R * unit >= 3 * L2` KV+Q+O rotation + multi-call CUDA Graph amortizing the ~8.2 µs replay floor).
   - **Cold-L2 Quantization** (`R * (in + out) >= 3 * L2` retaining all `R` output refs during capture so PyTorch allocator never aliases output buffers in L2).
   - **Interleaved ABBA & CUPTI Breakdown** (`bench_abba_cliffs.py` 3-round ABBA + `bench_cupti_breakdown.py` `pdl_on` vs `FSO_DISABLE_PDL=1`).

---

## 3. Non-Negotiable Architecture Constraints (7 Gates)

- **Gates 1 & 2 (Frozen Public Contract)**: Zero additions/modifications to `torch.ops` schemas, public API signatures/defaults, or `contracts/0.3.0/`.
- **Gate 3 (Clean Import)**: Zero `cutlass` / `tvm_ffi` / `_C` loaded at `import fish_scales_ops`; zero `DeprecationWarning`.
- **Gates 4 & 5 (Externalized Routing)**: Thresholds ONLY in `tuned/{sm90a,sm100,sm120a}.json`; zero shape-threshold sprawl in `_core/routing.py`.
- **Pure CuTe-DSL AOT Only**: All kernels authored in pure Python CuTe-DSL under `kernels/{sm90,sm100,sm120}/`, registered in `build/manifest_*.py`, routed in `_ops/<family>/<arch>.py`. **`fso_q_2b proj1` MUST be solved in pure CuTe-DSL AOT — NEVER by restoring `0.3.0`'s CUTLASS C++ `_C` path.**
- **Gates 6 & 7 (Binary Hygiene & Reachability)**: Every `.o`/`.cubin` MUST have `STACK=0, LOCAL=0, REG <= cap`, unique SHA256, `sm_90a` SASS stage-release + UDP (`BRA.U.ANY == 0` on normal dense), and `0` unreachable cubins.
- **Standalone Hygiene Commit**: Pre-existing `moe_topk_from_logits_u16_reg256_sm90` `STACK=8 -> 0` fix lands on its own dedicated branch/commit, strictly separated from performance commits.

---

## 4. Verified Root-Cause Matrix & Target Fixes

### A. Global / Harness / Hygiene
1. **SM90 Gate 6 (`moe_topk_from_logits_u16_reg256_sm90`, `STACK=8`)**: `kernels/sm90/moe_glue.py:603-657` hoists 8 `u16` loads before `if is_fp16 == 0:`, holding 8 `r0..r7` + 8 `v0..v7` + 8 predicates (`>7` Hopper `P0..P6` -> 3 `P2R`) = 33 GPRs (1 over 32-reg 100%-occ cliff -> spills `gridDim.x`). **Fix**: Move `if is_fp16 == 0:` outside loads so each converts directly into `v0..v7` (`REG<=30, STACK=0`).
2. **SM100 `FSO_DISABLE_PDL=1` Failure**: All 89 runtime SM100 kernels hardcode `use_pdl=True` and 62 GEMMs (`bs_gemm.py`, `smallm_gemm.py`, `moe.py`) lack runtime `pdl` gating on `griddepcontrol_*`. **Fix**: Thread runtime `pdl: Int32` into all SM100 runtime kernels, branch host `.launch(..., use_pdl=True/False)` on `pdl != 0`, and gate `griddepcontrol_wait` / `launch_dependents` on `pdl != 0`.

### B. RTX 5090 (`sm_120a`, 170 SMs)
1. **P0-1 `fso_q_2b proj1` (`4.3 -> 11.5 µs = 0.37×`) & `fc1` (`0.86×`)**: `_ops/dense/sm120.py:558-582` discards `(tm, tn)` from `plan_mxfp8_dense` and hardcodes `128×128` `dense_mxfp8_quant_sm120` (`10` CTAs on 170 SMs at `M=78`!) + double SMEM round-trip in `_drain_quant_128x128`. **Fix**: Add pure CuTe-DSL `dense_mxfp8_quant_{32x64,64x64,64x128}_sm120` with register-direct quant epilogue and route via `plan_mxfp8_dense`.
2. **P0-2 Dense MXFP8 & BSFP8 (`down M=1` `0.67×`, `down M=128-512` `0.71-0.80×`, `wqkv M=1..8/96..192`, `MLP M=96-256`, `o_tp2 M=1..2` `0.86×`, `BSFP8 M>=1024` `0.84-0.87×`)**:
   - `down M=1`: `ceil(170/40)=5 -> 200 CTAs > 170 SMs` + prologue `pdl_prologue(..., 1)` wave spill. **Fix**: Floor `target_s = sm_count // tiles_64` (`160` CTAs) + `pdl_prologue(..., 0)`.
   - `down M=128..512` & `wqkv/gate_up M=96..192`: `plan_hybrid_sk` skips K-split when `tiles <= sm_count`. **Fix**: Enable under-filled `128×128` Hybrid Stream-K (`k=4`/`k=2`) + clean mid-M wave routing.
   - `wqkv M=1..8`: `max_tgs = 408` sends `ntg=384` to 3-pass 128-SM `smallm`. **Fix**: Cap `max_tgs = 2 * sms` (`340`).
   - `o_tp2 M=1..2`: `m8_rt1` (52 KiB SMEM = 1 CTA/SM) sets `min_blocks_per_mp=2` (caps regs at 128). **Fix**: `min_blocks_per_mp=1`, drop dead zero-inits, specialize `kEpi=False`.
   - `BSFP8 M>=1024`: Single `64×128 cp.async` kernel (~457 TF). **Fix**: Add WS-TMA `128×128` BSFP8 CuTe-DSL kernel.
3. **P0-3 `MoE 30A3 M=1024` (`425 -> 561 µs = 0.76×`)**: `tuned/sm120a.json` `decode_m_gate: 64` traps `expected_m=64` on `16×64` (`12,288` CTAs, 4× weight reads). **Fix**: Lower `decode_m_gate` to `32` (decoupling `pf64`/`pf64x256` gates) and wire existing `mid32 (32×128)` from `moe_grouped.py:3782` if A/B wins at `em in (32, 64]`.
4. **P0-4 & P0-5 `paged decode / extend64 (0.62×)` & `decode Eager (~29 µs)`**:
   - Host: 17 `.view()` Tensor allocs + ~25 C++ metadata calls + `device_guard` + 13 DLPack marshals per `DecodePagedPlan.run()`, and `PrefillPagedPlan.run()` runs full `validate_inputs()`. **Fix**: Pre-cache handle/scalars/flat buffers on Plan, fast same-device check, add `run_fast` + raw `int64 data_ptr` fast AOT path (0 `.view()`s, 0 DLPack marshals, 0 public API change).
   - Kernel: `mxfp8_attn_paged_d128_sm120` sets `min_blocks_per_mp=3` (168-reg cap -> D=128 spills!). **Fix**: `min_blocks_per_mp=2` (255 regs, 0 spills) + cap `grid_x = min(tw, sm_count * 2)`.

### C. B300 (`sm_103` / `sm_100f`, 148 SMs = 74 2-SM Clusters)
1. **P0-6 Quantization & Router (`quantize_1x128_fp8 M>=512` `0.64-0.83×`, `1x32/silu/1x128_packed` `0.82-0.96×`, `moe_topk` `0.75-0.93×`)**:
   - `_ops/quant/sm100.py` lacks `quantize_1x128` override -> 8B loads/4B stores, 4× CTAs, `div.s64`. **Fix**: Add 16B `LDG.128/STG.128` 8-lane `quantize_1x128_lanes_sm100` (`fast_divmod_u32`, 1-wave cap).
   - `1x32/silu`: `_ldg_v4_u32` has `~{memory}` barrier + 16 unpacked FP32 regs (`reg_cap=96/112`). **Fix**: Pure `ld.global.nc.v4.u32` + packed BF16x2 amax/`mul.rn.f32x2` (`reg_cap<=64`) + `1x128_packed` 16B wide.
   - `MoESM100` lacks zero-SMEM `_reg256` topk (16.5 KB SMEM spill). **Fix**: Add `moe_topk_from_logits_{u16,f32}_reg256_sm100` + override `_topk_reg_suffix`.
2. **P0-7 Dense Cliffs (`shared_gate_up M=4096` `0.59×`, `wqkv_gated M=512/2048` `0.62/0.70×`, `MLP M=160/192`, Audio Tower `0.89-0.96×`)**:
   - `swizzle_size=8` pads `n_clusters` `4 -> 8` on `N=1024` (50% dummy clusters -> 2 waves) and `76 -> 80` on `gate_up M=160/192` (6-cluster 2nd wave). **Fix**: Gate `sw8` on `n_tiles` & wave boundaries; add `sw1` / `256×128` routing.
   - Missing tiles & redundant barriers: merge double `epilog_sync_barrier` in `bs_gemm.py:1195,1200`; add `sm100_peak_256x64_c2x1`, `sm100_qout_128x192_c1x1` (Audio `fc1 M=533` 3 waves -> 1 wave), 2-SM Swap-AB `sm100_sp_256x{64,128}_c2x1` (Audio `fc2`), bias-only no-`sRes` variant, and fix L143 `M=1079` 2-SM selection.
3. **P0-8 Qwen3.5 40L `M=1` (`0.97×`) / `padded 256/1` (`0.95×`) & `MoE Padded` (`0.93-0.95×`)**:
   - `moe_combine_sm100`: 8× serialized `LDG.128` + 64 threads (4× CTAs) + no pre-PDL prefetch. **Fix**: Pre-PDL routing prefetch + 8× back-to-back `LDG.128` + 256 threads.
   - `Sm100MoEFusedFc1Fc2Gemm`: missing `fso_wait_deferred_draw` (`148 < D <= 212`), `fso_resolve_first`, `list_regs_`, and L2 weight prefetch; drop `mBlk0` read, producer fence, and CTA-wide exit barrier.
   - `_ops/quant/sm100.py:247`: `warps_per_cta=32 -> 16` (`padded 256/1` `2,048 -> 256` CTAs) + `(s0 & ... & s7) < 0` all-`-1` early skip in `quantize_1x32_grouped_gather_wide_sm100` + 4-pair register `moe_build_routing_compact_sm100`.

### D. H200 (`sm_90a`, 132 SMs)
1. **P0-9 `ptxas` Uniform Datapath (UDP) Collapse (`wo/gdn_out M=256/512` `0.70-0.72×`, `MLP M=160/192` `0.82-0.89×`, `LLM 48L`, `Audio M=364` `0.66×`, `cubic M=2048` `0.90×`)**:
   - 12/25 normal dense cubins collapse UDP (`maxUR <= 31, BRA.U.ANY = 19-23, R2UR = 404-910`, adding `+0.126 µs/kb`). **Fix**: Wrap producer persistent `while` loop in single `if warp_idx == ... and elect_one_sync`, mark loop-carried `cid/tm/tn/kb/stage` `make_warp_uniform`, hoist WGMMA base descriptors outside K-loop, and enforce `BRA.U.ANY == 0` in Gate 6.
2. **Routing & Large-M Prefill (`0.94×`)**:
   - Prefer 2-WG `128×64` over 1-WG `64×128` on equal-wave ties (`M >= 512`), add `128×32_c1x1_s8`, gate `256×128_c1x2_s3` on `wave_eff >= 0.85` or `K >= 3072`, and emit `_noepi` (`ENABLE_EPILOGUE=False`) cubins for hot prefill tiles to fit Hopper's 32 KB L1 I-cache.

---

## 5. Multi-Agent Branch Isolation, Dedicated Review & GPU Lock Governance

1. **Coordinator Agent (Main Conversation)**:
   - Strictly performs **Architecture Governance, GPU Lock Serialization, and Active Subagent Monitoring** (following `.agents/skills/fso-perf-orchestrator/SKILL.md`).
   - Main workspace `/home/aniya/fish-scales-ops-v2` remains untouched on `main`.
2. **Disjoint Branch & Worktree per Modification Agent**:
   - Every modification agent works ONLY on its own dedicated branch and worktree `/home/aniya/fso-work/<branch_slug>` (local) and `~/fso-work/<branch_slug>/` (remote `b300` / `5090`). Zero shared CWD or `_lib/*.so`; zero concurrent AOT builds in the same directory.
3. **One Fresh Independent Reviewer Agent per Completed Branch**:
   - Upon completion of ANY modification branch, the Coordinator spawns a **brand-new** read-only Reviewer subagent (`fso_branch_reviewer`) dedicated solely to auditing that branch against THIS frozen document (`docs/perf/V2_POINTWISE_CONTRACT.md` untouched, 7/7 Gates, parity, locked ABBA & roofline evidence in `runs/perf/<task>/`). Only `BRANCH_APPROVED` branches merge into `perf/v2-pointwise-regression-fix`.
4. **Strict Per-Card GPU Serialization (Timing, Parity, `ncu`, `nsys`)**:
   - **H200**: `flock /home/aniya/fso-work/h200_gpu.lock -- <cmd>` + pre-check `nvidia-smi --query-compute-apps` empty.
   - **B300**: `flock /home/locks/gpu.lock -- <cmd>` (or `~/bin/gpulock`).
   - **RTX 5090**: `~/bin/gpulock "<agent>: <task>" --gpus 2 -- <cmd>`.

---

## 6. Verified `0.3.0` Source & Binary Provenance
- **H200 (`/home/aniya/fish-scales-ops`)**: git `a2f23342919254b661556c9f379e76dbce4aea29`; `_C.cpython-312-x86_64-linux-gnu.so` SHA256 `1dd3ea26b8d41c2c87cfaa4ce5cd5dd7cd284fdc804d3a91777fe38432b4593d`; `libnvrtc.so.13` `a49e67e8e74590f1e98de55c39c6287efd3f59e3c3797464d7bbe0fe01349b11`; `libnvrtc-builtins.so.13.0` `91dcd944d01da9c0f08fff5d779db136a47f6d62bdb63bae900d2f481e92c3a2`; `build_info={'source_build': True, 'version': '0.3.0', 'torch': '2.13.0+cu130'}`.
- **B300 (`~/fish-scales-ops`)**: git `a2f23342919254b661556c9f379e76dbce4aea29`; `_C.cpython-312-x86_64-linux-gnu.so` SHA256 `fd62638407318cf0c035e2a9de92b75acecc2404b74191af96621c2688e0f2a2`; `build_info={'source_build': True, 'version': '0.3.0', 'torch': '2.13.0+cu130'}`.
- **RTX 5090 (`~/fso-030-kit`)**: source tree (`csrc/` + `python/fish_scales_ops/`, excluding H200 `_nvrtc/`) **100% SHA256-identical** to `a2f23342919254b661556c9f379e76dbce4aea29`; `_C.cpython-312-x86_64-linux-gnu.so` SHA256 `fddf00e85bb82c2c9e2ede1c61536949fd28272c968d38caafc0d57630845ee8`; `build_info={'source_build': True, 'version': '0.3.0', 'torch': '2.13.0+cu130'}`.
