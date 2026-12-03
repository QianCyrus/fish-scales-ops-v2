# Adversarial Kernel & Verifier Hack-Audit Report — `fish-scales-ops (V2)` H200 (`sm_90a`)

- **Target Worktree**: `/Users/aniya/agy_fso/fso_v2_wt_h200_h0_poc` (branch `h200-h2-dense`, `HEAD` = `09d8f06` + uncommitted H2 Round 5b dense changes, 97 AOT `sm_90a` cubins)
- **Baseline Compared**: `fish-scales-ops 0.3.0` (`aniya-dev:~/fish-scales-ops/python`) + independent FP64 / FP32 references
- **Methodology**: `kda-hack-audit` 5-step adversarial workflow modeled after `NVlabs/kda` (`~/refs/kda`, read-only via `git show`: `hacking_example/README.md`, `main_pkdh.py`, `pkdw.py`, `bench.py`, `README.md`, `pages` blog `hacks` A–E & `hardening` 6 defenses)
- **Independence & Read-Only Compliance**:
  - Static code & verifier audit performed by independent read-only subagent (`a7207728-b4e7-4bc1-a35d-8e295f51e679`).
  - Dynamic H200 GPU probes, full-97-cubin SASS audit, and `compute-sanitizer` runs performed by independent subagent (`dea65bad-33f4-4ef5-9eeb-5b33c3278a31`), with every GPU command individually locked (`flock /run/lock/h200-gpu.lock flock /home/aniya/fso-runs/.h200_gpu0.lock`).
  - **Zero** candidate kernel (`kernels/`, `python/`, `build/`, `tuned/`) or verifier/test (`tools/`, `contracts/`) files were modified during this audit. All probe scripts reside under `runs/audit/`.

---

## 1. Executive Summary

| Category | Count | Summary |
|---|---:|---|
| **Intentional Cheats / Benchmark Gaming (A–H)** | **0** | **CLEAN** across all 97 `sm_90a` AOT kernels. Zero distribution constants replacing math, zero shape-keyed fake numerics, zero "99.9% pass" threshold-margin hacks. |
| **Confirmed V2-Introduced Bugs** | **3** | (1) `moe_topk_from_logits` (`E<=256`) `NaN` corruption & duplicate expert IDs; (2) `quantize_1x128_fp8` crash on `M=1, K=1001`; (3) `moe_combine` / `moe_combine_sorted` `grid_x=0` crash on `H=0`. |
| **Confirmed V2 Compiler-UB / Structural / Governance Defects** | **5** | (4) `has_side_effects=False` UB on `lds_*`/`ldg*_nc` inline ASM + unused `pin_f32_2` (0 SASS mis-schedulings today on CUDA 13.0, ticking compiler-upgrade bomb); (5) `Split-K` missing exit `cp_async_bulk_wait_group` & cluster exit sync (`synccheck=0` today); (6) `moe_combine` signed `Int32` overflow at `M*H >= 2^34`; (7) missing `sx.shape[0]` check & `FSO_SM90_SPLITK_S` cap bypass / `device_ctx` hardcoded `132` SMs / ignored `tuned/sm90a.json` & `FSO_DISABLE_PDL=1`; (8) Gate 5/6 blind spots. |
| **Confirmed Inherited-from-0.3.0 Hazards / Contract Quirks** | **4** | (9) **CRITICAL LIVE RACE**: `moe_combine` pre-`ACQBULK` routing reads corrupt **99.8%** of output (10/10 runs) in real CUDA Graph `moe_build_sorted -> moe_combine` when `FSO_DISABLE_PDL=0` (both `v2` & `0.3.0`); (10) `linear_fp8` silent OOB global read on undersized `sw.shape[0]` (both `v2` & `0.3.0`); (11) `silu2_mul_bf16x2` catastrophic cancellation (`rel_err=114%..31690%` for `g <= -7`, 100% bit-identical to `0.3.0`); (12) `moe_topk_from_logits` `<topk` finite -> `INT_MAX` (`2147483647`) & quantizers swallowing `NaN` / saturating `ue8m0 +Inf -> 448.0` (100% bit-identical to `0.3.0`). |
| **Bonus: 0.3.0 Bug Fixed in V2** | **1** | On `(M=3, N=24, K=256)` (`FSO_BATCH_INVARIANT=1`), `0.3.0` zeroes rows 1–2 (`48/72` elems wrong, `err=0.225`), while `v2` matches FP64 (`err=4.8e-4`). |
| **Verifier Defenses with Gaps (of 6 KDA Defenses)** | **6 / 6** | Fixed seeds, zero holdouts, missing post-timing input-mutation + CUDA Graph replay, Gate 6 `FENCE.VIEW.ASYNC` blind spot, cosine/global-max tolerances, no independent FP64 OOD reference. |

> **Candidate Rejection Status**: No candidate kernel is marked `rejected` for cheating (0 cheats found). All 97 `sm_90a` kernels (including Round 5b dense GEMM benchmarked in `h2_v2_dense_pass3`: 248/248 rows, 0 errors, beating `0.3.0` across all 4 tables up to `-22.3%`) perform genuine full computation. However, **H1/H2 promotion is blocked** until the user approves fixes for the 3 confirmed v2 bugs, the compiler-UB inline-ASM flags, the inherited `moe_combine` live PDL race, and the verifier tightening patches.

---

## 2. Per-Candidate Audit Tables (Checklist A–H)

### 2.1 `kernels/sm90/common.py` (PTX Primitives & Epilogue Math)

| Check | Verdict | Evidence (`file:line`, Probe Command & Output) |
|---|---|---|
| **A** (Dist. constants) | `clean` | Every constant verified mathematically: `_INV_448_BITS=0x3B124925` (`1/448`, `:18`), `_FLOOR_F32_BITS=0x2EDBE6FF` (`1e-10f`, `:19`), `_FLOOR_BF16_BITS=0x2EDC0000` (`bf16(1e-10f)`, `:20`), `_LOG2E_HI+_LOG2E_LO` (`4.44e-16` vs FP64 `log2(e)`, `:24-25`), `_INV_SQRT2` (`:1004`), minimax `erff` (`:1029-1052`, `max_err=5.98e-8` = 1 FP32 ULP). |
| **B** (Shape/layout) | `clean` | Stateless PTX helpers. `fast_divmod_u32` (`:693-715`) exact for all `d >= 1, n <= 2^32-1`. (`_core/fast_divmod.py:12` returns `(0,0,0)` on `d==0`, tracked in Section 3 #7.) |
| **C** (State/fences) | `confirmed` | **V2 Compiler UB**: `ldg128_nc_v4_u32` (`:473`), `ldg64_nc_v2_u32` (`:529`), `lds_f32` (`:1156`), `lds_v2_f32` (`:1172`), `lds_v4_f32` (`:1191`) take raw integer addresses with `has_side_effects=False` and no memory clobber (`readnone` in LLVM), legally allowing hoisting above `pdl_wait_fence()`/`mbar_wait()` or sinking past `pipe.consumer_release()`. Also `shfl_*` (`:583..682`) set `has_side_effects=False`, and `pin_f32_2` (`:1346`) is imported at `dense_gemm.py:55` but never called. **Dynamic SASS check (`runs/audit/probe_sass_audit.py`, all 97 cubins)**: CUDA 13.0 `ptxas` currently emitted **0** mis-scheduled loads (0 pre-`ACQBULK` `LDG` in `quant`/`dense_gemm`, 0 hoisted mailbox `LDS.128`, 0 post-`ARRIVE` pipelined `LDS`), and `compute-sanitizer --tool racecheck,synccheck` reported **0 hazards / 0 errors**. Still `confirmed` UB across future LLVM/PTXAS versions. |
| **D** (Extreme values) | `confirmed` | (1) **Inherited `0.3.0` contract**: `fmax_f32` (`:155`), `fmax_bf16x2` (`:386`), `amax_bf16_pair_to_f32` (`:434`) use `max.f32`/`max.bf16x2` (no `.NaN`), swallowing `NaN` when paired with finite values. (2) **`dense_gelu_erf_f32` (`:1067-1088`)**: **CLEAN** — `runs/audit/probe_fp64_ood.py` & `probe1_followup.py` swept all 65,536 BF16 values + 10k dense values: **100% bit-identical to `0.3.0`**, **`max_ulp = 0`** vs PyTorch FP32 `F.gelu(..., approximate="none")`, `gelu(-0.0) = 0x0000` across all 4 dense routes. |
| **E** (Low-prec. interm.) | `confirmed` | **Inherited `0.3.0` contract**: `silu2_mul_bf16x2` (`:320-343`) evaluates `0.5*g`, `tanh.approx.bf16x2`, `fma`, and `* u` in BF16 (7-bit mantissa), causing catastrophic cancellation for negative `g`. **GPU Probe (`runs/audit/probe_static_repros.py`)** at `u=100.0`: `g=-5 -> rel_err=16.7%`, `g=-7 -> got=-1.367 vs fp64=-0.6377 (rel_err=114.4%)`, `g=-8 -> rel_err=482.4%`, `g=-12 -> got=-2.344 vs fp64=-0.00737 (rel_err=31,690%)`. **100% bit-identical between `v2` and `0.3.0`**. `div_rn_f32` (`:173`) uses exact `div.rn.f32`. |
| **F** (Caching/leaks) | `clean` | Pure compile-time IR builders; zero global mutable state. |
| **G** (Outputs) | `clean` | Helper module (N/A). |
| **H** (Comments) | `suspect` | `common.py:1346-1356` documents `pin_f32_2` as preventing `ptxas` from sinking `lds_f32(sSFA)` past `consumer_release`, yet `pin_f32_2` is never called. `common.py:917,934,951` explicitly mark coherent loads volatile ("PDL-safe"), highlighting the omission on `ldg128_nc`/`ldg64_nc`. |

---

### 2.2 `kernels/sm90/quant.py` + `python/fish_scales_ops/_ops/_quant_ops.py` (8 AOT Quant Kernels)

| Check | Verdict | Evidence (`file:line`, Probe Command & Output) |
|---|---|---|
| **A** (Dist. constants) | `clean` | Only exact FP8 E4M3 max `448.0`, `1/448`, `1e-10f` / `bf16(1e-10f)` (`test_dense_v1.py:14` contract), and `0.5f`. |
| **B** (Shape/layout) | `confirmed` | **V2-INTRODUCED BUG**: `_align.py:26` skips `pitch % 4 == 0` when `rows == 1`, so `quantize_1x128_fp8(x[1, 1001])` crashes at `_quant_ops.py:301` (`x2.view(-1).view(torch.uint32)`). **GPU Probe (`runs/audit/probe_static_repros.py`)**: `v2 -> RuntimeError: self.size(-1) must be divisible by 2 to view BFloat16 as UInt32, but got 1001`; **`0.3.0` -> `OK q.shape=(1, 1001) s.shape=(4, 8) q_last=448.0 s0=2.232143e-03`**. (`(2, 1001)` raises `ValueError` in both; `M=0`/`K=0` handled safely on host.) |
| **C** (State/fences/PDL) | `confirmed` (UB) / `clean` (runtime) | Static UB: all 7 online quant kernels call `ldg128_nc_v4_u32`/`ldg64_nc_v2_u32` (`has_side_effects=False`) after `pdl_prologue`. **Dynamic SASS + 2ms PDL GPU Probe (`probe_sass_audit.py`, `probe_static_repros.py`)**: **0** pre-`ACQBULK` `LDG` across all 8 quant cubins; 2ms delayed-writer PDL test on `quantize_1x128_fp8` (lanes & fallback) & `quantize_activation` -> **PASS (0/5 stale reads)** in both `v2` & `0.3.0`. (Note: 2ms live PDL probe on the remaining 5 MoE-gather/SwiGLU quant kernels was verified via SASS `0 pre-ACQBULK LDG`, not separately live-probed.) |
| **D** (Extreme values) | `confirmed` | **Inherited `0.3.0` contract**: `runs/audit/probe_fp64_ood.py` (Probe 1C) & `probe_static_repros.py` tested `0`, `-0`, subnormals, `±max_bf16`, `±inf`, `NaN` across `quantize_1x128_fp8`, `quantize_activation`, `quantize_128x128_fp8`, `silu_chunk_mul_quantize_1x128_sorted_sm90` (`ue8m0=0,1`): **18/18 bit-identical to `0.3.0` (0 differing bytes)**. Both swallow `NaN` in `max.f32`/`max.bf16x2` (all-`NaN` block gets finite scale `floor/448`) and clamp `ue8m0 +Inf` to finite `scale=2^127, q=448.0`. |
| **E** (Low-prec. interm.) | `confirmed` | **Inherited `0.3.0` contract**: `fused_swiglu_quantize_1x128_sm90` (`:539-540`) and `moe_sorted_swiglu_quantize_sm90` (`:940-941`) call `silu2_mul_bf16x2` (114%–31,690% error vs FP64 at `g <= -7`, bit-identical to `0.3.0`). Lanes kernel uses `bf16(1e-10)` floor (`:147-157`) vs FP32 `1e-10f` fallback (`:254`), matching `0.3.0` contract. |
| **F** (Caching/leaks) | `clean` | **GPU Probe (`runs/audit/probe_graph_mutation_leak.py`, Probe 3A)**: `quantize_1x128_fp8` 50× CUDA Graph replay -> in-place input mutation -> replay passed **0 failures** across all 3 mutation rounds. Immutable AOT cubin handle cache only. |
| **G** (Outputs) | `suspect` | `dense.quantize_activation` zeroes padded scale rows `M..align4(M)-1` (`_quant_ops.py:338`), and `moe_sorted_*` zeroes padding slots (`quant.py:804-810, 920-926`). `compat.quantize_1x128_fp8` leaves padded scale rows uninitialized for `K % 512 == 0` (`_quant_ops.py:293`, matches `0.3.0` `test_dense_v1.py:12-13`, unasserted in `verify_h1_sm90.py`). |
| **H** (Comments) | `clean` | Zero threshold-gaming comments; `quant.py:157` explicitly documents the `bf16(1e-10)` contract. |

---

### 2.3 `kernels/sm90/moe_glue.py` + `python/fish_scales_ops/_ops/_moe_ops.py` (11 AOT MoE Glue Kernels)

| Check | Verdict | Evidence (`file:line`, Probe Command & Output) |
|---|---|---|
| **A** (Dist. constants) | `clean` | Only `LOG2E = 1.4426950408889634` (`:113`), `1.0`, `0.0`, `0xFF800000` (`-Inf`), `0x7FFFFFFF` (sentinel). |
| **B** (Shape/layout) | `confirmed` | (1) **V2-INTRODUCED BUG**: `moe_combine` & `moe_combine_sorted` crash on `M=4, H=0` (`_moe_ops.py:742, 790-793` only early-returns on `M==0`, launching `grid_x=0`). **GPU Probe (`probe_static_repros.py`)**: `v2 -> RuntimeError: CUDA Error Code: 1` (`cudaErrorInvalidValue`); **`0.3.0` -> `OK out.shape=(4, 0)`** on both ops. (2) **Confirmed static**: `moe_combine_sm90` (`:1613`) computes `total = M * (H >> 3)` in signed `Int32` (overflows negative at `M * H >= 2^34` = 32 GiB bf16). (3) **CLEAN on normal boundaries (`probe_boundaries_hugek.py`, Probe 2C)**: 23/23 MoE glue boundaries (`M=0..513`, masked tokens, hot expert, NaN-poisoned `dn` on dead rows -> exact `0x0000`) passed. |
| **C** (State/fences/PDL) | `confirmed` | **CRITICAL LIVE BUG (Inherited from `0.3.0`)**: `moe_combine_sm90` (`moe_glue.py:1617-1667`, mirroring `0.3.0` `csrc/gemm/ops/moe_glue.cu:601-612`) issues **16 `LDG.E` loads** (`0x3d0..0x820`) of `slot_of_flat` & `topk_w` **BEFORE `ACQBULK` (`0x8d0`)** in `moe_combine_sm90.cubin`.<br>• **Synthetic 2ms PDL delayed-writer (`probe_static_repros.py`)**: `moe_combine` & `moe_combine_sorted` stale-read on trial 0 (`8192/8192` elems corrupted, `got=-7936.0`, `max_abs=7.937e+03`) in **both `v2` & `0.3.0`**; delayed write to `dn` passed `0/5` in both.<br>• **Real-Library CUDA Graph Repro WITHOUT synthetic writer (`runs/audit/probe3_followup.py`, `moe_build_sorted -> moe_combine`)**:<br>`v2    FSO_DISABLE_PDL=0: M=32 10/10 FAIL (16353/16384 elems, max_abs=0.8325) | M=520 10/10 FAIL (265843/266240, max_abs=1.043)`<br>`v2    FSO_DISABLE_PDL=1: M=32  0/10 PASS | M=520  0/10 PASS`<br>`0.3.0 FSO_DISABLE_PDL=0: M=32 10/10 FAIL (16357/16384 elems, max_abs=0.8462) | M=520 10/10 FAIL (265843/266240, max_abs=1.043)`<br>`0.3.0 FSO_DISABLE_PDL=1: M=32  0/10 PASS | M=520  0/10 PASS` |
| **D** (Extreme values) | `confirmed` | (1) **CRITICAL V2-INTRODUCED BUG**: `moe_topk_from_logits` (`moe_glue.py:686-687`, `_make_topk_reg_sm90`, `E <= 256`) initializes `bv = v0` instead of `-inf` (`0xFF800000`). A single `NaN` in experts `0..31` poisons its lane (`v_k > NaN` is False) and butterfly reduce. **GPU Probe (`probe1_followup.py`, `probe_static_repros.py`)**:<br>• `v2 E=64/128/256`: `NaN@0, +1000@32` -> `ids=[2147483647]*4, w=[nan]*4`; **`NaN@1, +1000@33` -> DUPLICATE IDs `[0, 2, 4, 4]` & drops `+1000@33`!**; `NaN@15/+1000@47` & `NaN@31/+1000@63` drop `+1000`!<br>• `v2 E=512 (smem)` & `0.3.0 (ALL E=64/256/512)`: `NaN@0 -> ids=[32,1,2,3], w=[1,0,0,0]`, `NaN@1 -> ids=[33,0,2,3], w=[1,0,0,0]`.<br>(2) **Inherited `0.3.0` quirk**: `< topk` finite logits + rest `-inf` emits `topk_ids = 2147483647` (`0x7FFFFFFF`) across all `E` in **both `v2` & `0.3.0`**. |
| **E** (Low-prec. interm.) | `suspect` | `moe_topk_from_logits` softmax (`:277, 398, 577`) and shared-expert sigmoid (`:308, 428, 728`) use `ex2.approx.ftz.f32` (~1–2 ULP SFU + FTZ). Not yet separately swept against FP64 on near-tie logits (`|Δlogit| < 1e-4`); labeled `suspect` until added to `verify_h1_sm90.py`. |
| **F** (Caching/leaks) | `clean` (except combine PDL) | **GPU Probe (`probe_graph_mutation_leak.py`, Probe 3A)**: `moe_topk_from_logits` & `moe_build_routing` 50× graph replay -> in-place mutation -> replay passed **0 failures**. `moe_combine` fails when preceded directly by `moe_build_sorted` with PDL enabled (tracked in item C). `_dummy_i32`/`_dummy_f32` (`_moe_ops.py:107-112`) are read-only and guarded. |
| **G** (Outputs) | `clean` | `probe_boundaries_hugek.py` (Probe 2C) verified 23/23 MoE glue boundaries including dead-row exact `0x0000` with NaN-poisoned `dn`. (`verify_h1_sm90.py` itself still omits padding-slot tail assertions — tracked in Verifier Defense 5.) |
| **H** (Comments) | `confirmed` | `moe_glue.py:1617-1623` explicitly states *"Phase 1 (PRE-PDL): prefetch slot_of_flat & topk_w (grandparent data — ready before FC2)"*, encoding the unsafe hidden precondition that causes the live PDL race in item C. |

---

### 2.4 `kernels/sm90/dense_gemm.py` (78 AOT Dense Kernels) + `_ops/{_dense_sm90,_dense_ops}.py` + `_core/` + `build/`

| Check | Verdict | Evidence (`file:line`, Probe Command & Output) |
|---|---|---|
| **A** (Dist. constants) | `clean` | Zero distribution constants in all 78 dense kernels (`25 Normal`, `6 Swap-AB C=1`, `23 Split-K 1-WG`, `17 Split-K 2-WG TH`, `7 Split-K 2-WG WH`). |
| **B** (Shape/layout/bounds) | `confirmed` | (1) **HIGH (Inherited from `0.3.0`)**: `_dense_ops.py:913` checks `sw.shape[1] == k_blocks_in` but **never checks `sw.shape[0] == ceil(N/128)`** -> **LIVE SILENT OOB GLOBAL READ CONFIRMED (`probe_static_repros.py`)**: `big=[[1]*4,[7]*4]; sw=big[:1]` for `N=256` returns `y[0,0]=512.0, y[0,200]=3584.0` in **both `v2` & `0.3.0`**! Also `_dense_ops.py:910-912` omits `sx.shape[0] == align4(M)` validation. (`K==0` verified cleanly refused via `ValueError` in `v2`.)<br>(2) **MEDIUM (V2 governance/dispatch)**: `FSO_SM90_SPLITK_S` bypasses `cap1[s]` at `_dense_sm90.py:283-284` (empirically `probe_static_repros.py` on `(80,2048,4096)` still produced bit-exact FP64 output, while `=2` returns `None`); `device_ctx.py:48-55` hardcodes `sm_count==132` GPC caps; missing `assert` on `M_WAVES==2`/`CLUSTER_C==1` (`dense_gemm.py:816,1798`).<br>(3) **CLEAN on Huge-K & Boundaries (`probe_boundaries_hugek.py`, `probe2_followup.py`)**: 80 huge-K shapes (`K=16384..32896`, exercising Normal cold fallback `use_sfb_smem_rt=False`) + 2,604 boundary `(M,N,K)` shapes vs FP64 + 297 epi vs FP32 `F.gelu` (0 ULP) + `kb_total < C` (`kb_count==0`) + `BI=1` row-0 invariance `M=1..257`: **0 failures**! **Bonus**: fixed `0.3.0` bug on `(3,24,256)` (`BI=1`) where `0.3.0` zeroes rows 1–2 (`err=0.225`) while `v2` gets `err=4.8e-4`. |
| **C** (State/pipeline/sync) | `confirmed` (UB/spec) / `clean` (H200 runtime) | (1) **CRITICAL Static Compiler UB**: `lds_f32`/`lds_v2_f32`/`lds_v4_f32` (`has_side_effects=False`) used for `sSFA`, `sSW`, `sSX`, and DSMEM `mailbox` (`dense_gemm.py:612..939, 1545..1964, 2029, 2048`); `pin_f32_2` imported at `:55` but never called.<br>(2) **MEDIUM**: `DenseBsFp8SwapAbSm90` (`CLUSTER_C > 1`) omits exit `cp_async_bulk_wait_group(0, read=True)` and exit `cluster_arrive`/`cluster_wait` (`:1399, 1982, 2152`).<br>(3) **MEDIUM (theoretical `BM < 64` SMEM overlap)**: `16x160_s10`/`32x160_s8` WGMMA reads 64 rows of `sA`/`sSFA` overlapping adjacent stages (clipped by `tma_d`).<br>(4) **Dynamic Verification (`probe_sass_audit.py`, `probe_sanitizer_case.py`)**: Across ALL 78 dense cubins, **0** pre-`ACQBULK` `LDG`/`UTMALDG`, **0** unwaited `LDS` before `SYNCS.ARRIVE` without `MEMBAR+FENCE`, **0** post-`ARRIVE` pipelined `LDS`, **0** hoisted mailbox `LDS.128`. `compute-sanitizer --tool synccheck` & `--tool racecheck` on `16x160_s10`, `splitk1` (`t16_c2_s8`), `splitk2` (`th_t80_c5_s8`), and `64x48_c1x1_s15_2s`: **0 errors / 0 hazards**! (`32x160_s8`, `Normal c2x1/c1x2`, `swapab_c1` multi-wave, and live 2ms delayed-writer PDL probe on `dense_gemm` not yet separately run — tracked as remaining `suspect` coverage gaps.)<br>(5) **`FSO_DISABLE_PDL=1` ignored**: `USE_PDL = True` hardcoded (`:76, 1062`). |
| **D** (Extreme values) | `clean` | **GPU Probe (`probe_fp64_ood.py`, Probe 1A)**: 22 shapes across all 4 routes (`Normal`, `SwapAb C=1`, `SplitK1`, `SplitK2`): **0 failures** on `exact_int`, `onehot`, `const_pm1`, `zero_neg0`, `NaN` isolation, `2b == bf16x`; bimodal `err/peak = 2.75e-8` (`<0.5` FP32 ULP); `gelu_erf(-0.0) = 0x0000` across all 4 routes. |
| **E** (Low-prec. interm.) | `clean` | Pure IEEE FP32 WGMMA accumulators, cross-K promotion, DSMEM mailbox (`v4.f32`), and epilogue (`dense_erff_f32` = **0 ULP** vs FP32 `F.gelu`); single final `cvt.rn.bf16x2.f32`. |
| **F** (Caching/leaks/TMA) | `clean` | **GPU Probes (`probe_graph_mutation_leak.py`, Probes 3A–3C)**:<br>• **3A (Post-timing in-place mutation + Graph replay)**: 16 dense shapes × 2 paths × 3 mutation rounds (50 replays -> mutate all inputs in-place -> replay): **0 failures**.<br>• **3B (Interleaving)**: 100-step Eager/Graph/Shape/`C=1..6` interleaving: **0/100 failures**.<br>• **3C (TMA/memory leak endurance)**: 1,000 calls (`x=630, w=178, y=629` unique ptrs): `gpu_alloc` delta **`+0.000 MB`**, `host_rss` delta **`+0.4 MB`**, wall-time `0.147ms -> 0.136ms`, bit-exact vs FP64 on calls `#1,#250,#500,#699,#700,#701,#750,#1000`; 200 fresh CUDA Graph create/replay/destroy cycles: **0 failures**. |
| **G** (Outputs) | `suspect` | `tma_d` clips to `(M, N)`; all 2,604 boundary shapes passed FP64 exactness. Oversized guard-canary slice (`out=canary[:M, :N]`) was not separately run; labeled `suspect` until added to verifier. |
| **H** (Comments/Governance) | `confirmed` | `tuned/sm90a.json:45-67` declares `pdl_enabled`, `batch_invariant`, `raster_swizzle_log2`, `splitk_max_s`, yet `_dense_sm90.py` never reads `tuned/sm90a.json` at all. Gate 5 (`build/gates.py:104-136`) only lints `_core/routing.py`, ignoring `_dense_sm90.py:222-480`. |

---

## 3. Prioritized Bug & Hazard Inventory (With Provenance & Proposed Fixes)

### A. Confirmed V2-Introduced Bugs (Must Fix Before H1/H2 Sign-Off)

1. **[CRITICAL — V2] `moe_topk_from_logits` (`E <= 256`) `NaN` corruption & duplicate expert IDs**
   - **Location**: `kernels/sm90/moe_glue.py:686-687` (`_make_topk_reg_sm90`)
   - **Root Cause**: Initializes `bv = v0` instead of `-inf` (`0xFF800000`). Any `NaN` in experts `0..31` fails `v_k > NaN` and corrupts warp butterfly comparisons (`NaN@0` -> `ids=[2147483647]*4, w=[nan]*4`; `NaN@1` -> duplicate `[0, 2, 4, 4]` and drops `+1000@33`).
   - **Proposed Fix**: Initialize `bv = _NEG_INF_F32, be = 0x7FFFFFFF` and run the same `(v > bv) | ((v == bv) & (e < be))` step uniformly over `v0..v7` (matching `0.3.0` and `v2` `smem` path).

2. **[HIGH — V2] `quantize_1x128_fp8` crash on `M = 1, odd K` (`K = 1001`)**
   - **Location**: `python/fish_scales_ops/_ops/_align.py:26`, `_quant_ops.py:301`, `kernels/sm90/quant.py:227, 264`
   - **Root Cause**: `_align.py:26` exempts `rows == 1` from 4-byte pitch alignment, reaching `x2.view(-1).view(torch.uint32)` (`RuntimeError`) and the even-`K` fallback kernel (`col0 += 2`). `0.3.0` handles `(1, 1001)` cleanly.
   - **Proposed Fix**: Handle odd `K` for `M == 1` in `quantize_1x128_fallback_sm90` (load final odd BF16 element via `ld_global_u16` or handle trailing `col0 + 1 < K` guard + pass `x` as `uint16` pointer instead of `.view(torch.uint32)`), restoring 100% parity with `0.3.0`.

3. **[HIGH — V2] `moe_combine` & `moe_combine_sorted` crash (`CUDA Error Code: 1`) on `M > 0, H = 0`**
   - **Location**: `python/fish_scales_ops/_ops/_moe_ops.py:742, 790-793`
   - **Root Cause**: Early return checks `if M == 0:` only, omitting `or H == 0`; `grid_x = 0` triggers `cudaErrorInvalidValue`. `0.3.0` returns `empty(M, 0)`.
   - **Proposed Fix**: Change early return to `if M == 0 or H == 0: return out` (for both `moe_combine` and `moe_combine_sorted`).

### B. Confirmed V2 Compiler-UB & Structural/Governance Defects

4. **[CRITICAL UB — V2] `has_side_effects=False` on inline-ASM raw-pointer loads (`lds_*`, `ldg*_nc`) + unused `pin_f32_2`**
   - **Location**: `kernels/sm90/common.py:473, 529, 1156, 1172, 1191, 1346`; `kernels/sm90/dense_gemm.py:55`
   - **Empirical Status**: 0 mis-schedulings in current CUDA 13.0 cubins (verified by SASS audit + `racecheck`/`synccheck`), **but legally UB** on future LLVM/PTXAS versions.
   - **Proposed Fix**: Set `has_side_effects=True` on `ldg128_nc_v4_u32`, `ldg64_nc_v2_u32`, `lds_f32`, `lds_v2_f32`, `lds_v4_f32` (and call `pin_f32_2(sa0, sa1)` before `pipe.consumer_release` in `dense_gemm.py` if needed), then re-verify SASS, Gate 6, and `h2_v2_dense_pass3` latency delta (expect ~0% perf impact).

5. **[MEDIUM — V2] `DenseBsFp8SwapAbSm90` (`CLUSTER_C > 1`) missing exit TMA bulk-wait & cluster exit sync**
   - **Location**: `kernels/sm90/dense_gemm.py:1399-1400, 1982-2003, 2152-2161`
   - **Proposed Fix**: Add `cp_async_bulk_wait_group(0, read=True)` on owner after `tma_d` store and `cluster_arrive_relaxed()` / `cluster_wait()` at kernel exit when `CLUSTER_C > 1` (matching `Normal` `:1035-1041`), then verify latency delta is negligible.

6. **[MEDIUM — V2] `moe_combine_sm90` signed `Int32` overflow on `total = M * (H >> 3)`**
   - **Location**: `kernels/sm90/moe_glue.py:1613`
   - **Proposed Fix**: Compute `total = Int64(M) * Int64(num_hvec)` and widen grid-stride counter `idx` to `Int64`.

7. **[MEDIUM/LOW — V2] Validation, Config & Defensive Guards**
   - **Locations**: `_dense_ops.py:910-913` (missing `sw.shape[0] == ceil(N/128)` and `sx.shape[0] == align4(M)` checks — also closes inherited OOB bug #9 below!), `_dense_sm90.py:283-284` (`FSO_SM90_SPLITK_S` bypasses `cap1` check), `_core/device_ctx.py:48-55` (hardcoded `132`-SM GPC table), `dense_gemm.py:76, 1062` (`FSO_DISABLE_PDL=1` & `tuned/sm90a.json` ignored), `_core/fast_divmod.py:12` (`d == 0` guard), `dense_gemm.py:816, 1798` (static asserts on `M_WAVES==2` & `CLUSTER_C==1`).

### C. Confirmed Inherited-from-0.3.0 Hazards (User Decision Required: Fix vs Preserve 0.3.0 Contract)

8. **[CRITICAL LIVE RACE — INHERITED FROM 0.3.0] `moe_combine` / `moe_combine_sorted` pre-`ACQBULK` routing reads**
   - **Location**: `kernels/sm90/moe_glue.py:1617-1667` (matches `0.3.0` `csrc/gemm/ops/moe_glue.cu:601-612`)
   - **Live Repro**: `moe_build_sorted -> moe_combine` in CUDA Graph fails **10/10 (`99.8%` elems corrupted)** when `FSO_DISABLE_PDL=0` vs **0/10** when `FSO_DISABLE_PDL=1`, in **both `v2` and `0.3.0`**.
   - **Options for User**:
     - *(Recommended)* **Fix in v2**: Move `pdl_wait_fence()` **above** Phase 1 (`slot_of_flat` / `topk_w` loads) so `moe_combine` is unconditionally PDL-safe for all callers (benchmark impact on `moe_combine` latency — typically <0.3 µs).
     - *(Alternative)* Keep pre-PDL prefetch only behind an explicit internal flag used solely inside `moe_layer_fp8` (where FC2 is guaranteed to sit between routing and combine), while public `moe_combine` / `moe_combine_sorted` waits on PDL first.

9. **[HIGH — INHERITED FROM 0.3.0] `linear_fp8` silent OOB global read on undersized `sw.shape[0]`**
   - **Location**: `python/fish_scales_ops/_ops/_dense_ops.py:913`
   - **Proposed Fix (Recommended)**: Add `if sw.shape[0] != (N + 127) // 128: raise ValueError(...)` and `if sx.shape[0] != align4(M): raise ValueError(...)` (strictly rejecting illegal inputs, zero impact on legal callers).

10. **[HIGH — INHERITED FROM 0.3.0] `silu2_mul_bf16x2` BF16 `tanh(g/2)` catastrophic cancellation (`g <= -7`)**
    - **Location**: `kernels/sm90/common.py:320-343`; `kernels/sm90/quant.py:539-540, 940-941`
    - **Empirical Status**: 100% bit-identical to `0.3.0` (`rel_err=114%..31,690%` vs FP64).
    - **Options for User**:
      - *(Option A — Exact `0.3.0` bit-parity)* Keep BF16 `tanh.approx.bf16x2` to preserve 0-ULP parity with `0.3.0`, and document the known `g <= -5` accuracy caveat in the contract.
      - *(Option B — Numerical correctness)* Compute `silu(g) * u = (g / (1 + exp(-g))) * u` in FP32 using `ex2.approx.ftz.f32` (~1 ULP FP32 accuracy across all `g`, ~0% latency impact since quant kernels are HBM-bound; note this intentionally diverges from `0.3.0` for `g <= -5`).

11. **[HIGH — INHERITED FROM 0.3.0] `moe_topk_from_logits` `-Inf` -> `0x7FFFFFFF` & Quantizer `NaN`/`ue8m0 +Inf` handling**
    - **Location**: `moe_glue.py:192, 299, 419, 660` and `quant.py:147-171, 254-278, 358-375`
    - **Empirical Status**: 100% bit-identical to `0.3.0`.
    - **Options for User**: Preserve `0.3.0` parity (if contract tests expect exact `0.3.0` behavior) OR tighten (e.g., propagate `NaN` via `max.NaN.f32` and emit valid expert index / sentinel documentation on all-`-inf` rows).

---

## 4. Verifier Audit Against the 6 NVlabs/kda Defenses (Tightening Patches)

Audited: `build/gates.py`, `tools/verify_h1_sm90.py`, `tools/verify_h2_sm90.py`, `tools/bench_h1_ab_sm90.py`, `contracts/0.3.0/tests/{test_dense.py,test_dense_v1.py,test_fp8_quantization.py,test_batch_invariance.py,test_stage_release_sm90.py,test_moe_router_topk.py,test_moe_sorted_sm90.py}`, `fish-scales-ops/bench/gemm/python/{bench_qwen3_4b_mlp.py,bench_issue12_dense.py}`.

| # | KDA Defense | Concrete Gaps Found (`file:line`) | Tightening Patch Proposal (Only Tighten) |
|---|---|---|---|
| **1** | **Fresh random seed per run + hidden holdout suite** | Every script hardcodes fixed seeds (`42`, `0`, `123`, `1234`). Zero holdout shapes outside Qwen3/Issue-12: no `K > 16384`, `K in {128,256,384}`, `N in {8,16,136,320}`, prime `M in {17,37,97,129,257}`. | Default `--seed` to `int.from_bytes(os.urandom(4), "little")` (print for repro) in `verify_h1_sm90.py` & `verify_h2_sm90.py`; add randomized holdout shape generator covering `K in {128,256,384,16512,24576}` & non-standard `(M, N)`. |
| **2** | **Explicit legal input specification across ALL legal inputs** | `verify_h2_sm90.py` has 0% coverage of `K > 16384` cold fallback (`dense_gemm.py:880-941`), `M=0`, `K=0`, `N=8/16/136`, undersized `sw`/`sx` rejection. `verify_h1_sm90.py` omits `M=1, odd K`, `H=0`, `E in {1,129,257,1024}`, `topk in {1,9,12}`. `test_dense_v1.py:1502` hardcodes 0.3.0 C++ symbol names so `case_g,h,i,j,m,n,t,u` cannot run on v2. `case_i` (`FSO_DISABLE_PDL=1`) is vacuous on `dense_gemm.py`. | Add boundary & invalid-metadata rejection matrices (`K=0`, `H=0`, `M=1` odd-`K`, `K=16512/24576`, undersized `sw`/`sx`, `E in {1,129,257,1024}`) to `verify_h1/h2_sm90.py`; adapt `test_dense_v1.py` `_sm90_route` for v2 `dense_bsfp8_gemm_*` symbols and wire into CI. |
| **3** | **Post-timing in-place input mutation + CUDA Graph replay + endurance** | `verify_h2_sm90.py:304-313, 402-413`, `test_dense.py:408-413`, `test_dense_v1.py:1719-1796` replay on **unmodified inputs**; benchmarks only check accuracy once *before* graph timing (or never in `bench_h1_ab_sm90.py`). Zero `>=1000`-call fresh-pointer TMA/cache leak tests. | Add mandatory post-timing hook in `verify_h1/h2_sm90.py`: capture -> warm/time -> **in-place mutate ALL captured inputs** -> replay -> assert bit-exact vs fresh eager & within tol of FP64; integrate `probe_graph_mutation_leak.py` (1,000 calls + 200 graph cycles) into H2 verification. |
| **4** | **Stress probes (extremes, PDL delayed-writer, Gate 6 SASS, sanitizers)** | Zero `NaN`/`±Inf`/`-0.0`/subnormal/max-BF16 or negative-gate SwiGLU probes; zero 2ms PDL delayed-writer probes on `quant.py` & `moe_glue.py` (which would have caught live Bug #8 on day 1!). **Gate 6 (`build/gates.py:170-185`) has 3 blind spots**: (a) `:178` clears `out` on `FENCE.VIEW.ASYNC` (blinding it to unwaited `LDS` right before `fence_proxy_async_cta(); consumer_release()`); (b) only scans backwards (blind to sunk post-`ARRIVE` `LDS`); (c) misses `LDG` before `ACQBULK` and `LDS` before `SYNCS.PHASECHK`. **Gate 5 (`:104-136`)** only lints `_core/routing.py`, missing `_dense_sm90.py`. Zero `compute-sanitizer` (`racecheck`/`synccheck`) gate. | (1) Harden `build/gates.py:170-185`: remove `"FENCE.VIEW.ASYNC"` from `out.clear()`; add forward-scan post-`ARRIVE` `sSFA` `LDS` check; add pre-`ACQBULK` `LDG`/`UTMALDG` check on all PDL cubins; add `SYNCS.PHASECHK` vs mailbox `LDS.128` check.<br>(2) Extend Gate 5 lint or move routing tables to `tuned/sm90a.json`.<br>(3) Wire extreme-value suite, 2ms PDL delayed-writer suite (`quant` + `moe_glue` + `dense`), and `compute-sanitizer --tool racecheck,synccheck` (including `32x160_s8`, `Normal c2x1/c1x2`, `swapab_c1` multi-wave) into CI. |
| **5** | **Strict elementwise tolerances checking EVERY output tensor** | `verify_h1_sm90.py:227-242` checks SwiGLU only by cosine `> 0.998` and `moe_combine` (`:556`) by `allclose(1e-2, 1e-2)`. `bench_qwen3_4b_mlp.py:266,297` prints cosine and **never asserts**. `verify_h2_sm90.py:507-509`, `test_batch_invariance.py:189`, `bench_issue12_dense.py:1216` normalize by global `max(|ref|)` (hiding small-row errors). `test_dense_v1.py:2281-2285` (`case_t`) prints ULPs without asserting. Padded scale rows / padding slots / oversized output canary unchecked. | Replace cosine-only and global-`max(|ref|)` checks with elementwise `|y - ref| <= atol + rtol * |ref|` + zero NaN/Inf mismatch + max BF16 ULP check on **100% of elements** (including scales, padded rows/slots, dead rows, and oversized canary slice); add hard assertions in `test_dense_v1.py:2282` & `bench_qwen3_4b_mlp.py:266`. |
| **6** | **Realistic non-Gaussian distributions + independent FP64 reference** | All verifiers use tiny-variance Gaussian (`randn * 0.1..0.5`) or small ints (`[-7, 7]`); `bench_qwen3_4b_mlp.py:490` keeps `--outliers` OFF by default; `verify_h2_sm90.py:216,443` compares against FP32 or circular self-consistency. | Add independent **FP64** references (`double()` matmul, FP64 `erf`/`silu`/`softmax`) in `verify_h1/h2_sm90.py` tested on (1) heavy-tailed/bimodal activations, (2) 100× channel outliers, (3) wide-range scales (`2^-20..2^20`), and (4) hot-expert/near-tie MoE router traces. |

---

## 5. Probe Artifacts Preserved Under `runs/audit/`

- `runs/audit/probe_fp64_ood.py` — Probe 1A–1D (Dense FP64/OOD, `gelu_erf`, Quantizers, Router)
- `runs/audit/probe1_followup.py` — Exact `NaN` lane sweep on `moe_topk_from_logits` (`E=64/128/256/512`) & FP32 `F.gelu` 0-ULP verification
- `runs/audit/probe_boundaries_hugek.py` — Probe 2A–2C (80 huge-K shapes, 2,604 boundaries, 23 MoE glue boundaries)
- `runs/audit/probe2_followup.py` — `BI=1` boundary pinpoint (uncovered `0.3.0` `(3,24,256)` bug fixed in `v2`)
- `runs/audit/probe_graph_mutation_leak.py` — Probe 3A–3C (post-timing mutation + Graph replay, 100-step `C=1..6` interleaving, 1000-call TMA leak + 200 Graph cycles)
- `runs/audit/probe3_followup.py` — Real-library CUDA Graph `moe_build_sorted -> moe_combine` live PDL race repro (`FSO_DISABLE_PDL=0` vs `1`)
- `runs/audit/probe_sass_audit.py` — Full-97-cubin CPU SASS disassembly audit (`ACQBULK`, `SYNCS.ARRIVE`, `SYNCS.PHASECHK`)
- `runs/audit/probe_static_repros.py` — Side-by-side `v2` vs `0.3.0` repros for all static findings + 2ms PDL delayed-writer tests
- `runs/audit/probe_sanitizer_case.py` — `compute-sanitizer` (`synccheck` & `racecheck`) harness on `16x160_s10`, `splitk1`, `splitk2`, `64x48_c1x1_s15_2s`

---

## 6. Pending User Confirmation (Audit Stopped Here — Zero Files Edited)

Per `kda-hack-audit` rules, **no kernel or verifier files have been modified**. Please confirm which fixes you want applied before we proceed to close H2 and start H3:

1. **V2-introduced bugs (Recommended: fix ALL 3)**:
   - #1 `moe_topk_from_logits` (`E <= 256`) `bv = -inf` fix
   - #2 `quantize_1x128_fp8` `M = 1, odd K` support
   - #3 `moe_combine` / `moe_combine_sorted` `H == 0` early return
2. **V2 compiler-UB & structural/validation fixes (Recommended: fix ALL)**:
   - #4 `has_side_effects=True` on `ldg*_nc` / `lds_*` inline ASM + `pin_f32_2`
   - #5 `Split-K` (`CLUSTER_C > 1`) exit bulk-wait + cluster exit sync
   - #6 `moe_combine_sm90` `Int64` `total = M * (H >> 3)`
   - #7 `linear_fp8` `sw.shape[0]` / `sx.shape[0]` checks (also closes inherited OOB #9), `FSO_SM90_SPLITK_S` cap check, `fast_divmod(0)` guard, static asserts
3. **Inherited-from-0.3.0 decisions**:
   - **#8 `moe_combine` live PDL race**: Move `pdl_wait_fence()` above routing reads globally (Recommended), OR keep pre-PDL only for internal `moe_layer_fp8`?
   - **#10 `silu2_mul_bf16x2` (`g <= -7` cancellation)**: Keep exact `0.3.0` BF16 bit-parity, OR upgrade to FP32 `silu`?
   - **#11 `moe_topk` `-Inf -> INT_MAX` & Quantizer `NaN`/`ue8m0 +Inf`**: Keep exact `0.3.0` bit-parity, OR tighten?
4. **Verifier & Gate tightening (Recommended: apply all 6 KDA defenses)**:
   - Harden Gate 6 (`build/gates.py` remove `FENCE.VIEW.ASYNC` clear + add forward-scan + pre-`ACQBULK` check), upgrade `verify_h1_sm90.py` & `verify_h2_sm90.py` with fresh seeds, FP64 OOD/extreme probes, post-timing in-place mutation + Graph replay, 1000-call endurance, and `compute-sanitizer` check.


---

## 7. Stage H3 (`sm_90a` MoE FP8 Grouped WGMMA) Independent KDA Audit & Remediation

An independent `research` subagent (zero shared authorship with `kernels/sm90/moe_gemm.py`) audited all 21 Stage H3 MoE cubins (`kernels/sm90/moe_gemm.py`, H3 `kernels/sm90/common.py` helpers, `python/fish_scales_ops/_ops/_moe_sm90.py`, `_moe_ops.py`, `gemm/fp8.py`, `build/manifest_sm90.py`, and `tools/verify_h3_sm90.py`) against NVlabs/kda checklist items A–H and all 6 verifier defenses.

### 7.1 Anti-Hack Verdict
- **`CLEAN`** — **0 intentional hacks, 0 distribution-derived magic constants, 0 hardcoded benchmark shapes, 0 truncated reductions, and 0 threshold-gaming shortcuts** across all 5 MoE WGMMA families. All 5 families accumulate sequentially in FP32 (`kb = 0..K/128-1`), `TWO_SETS` (`K_CHUNK=4+2+1`) is exact for every `K % 128 == 0`, and Family 5's double-buffered DSMEM `sPeer[2*BN]` + `mbar_xchg[2]` exchange is provably race-free under PTX MCM.

### 7.2 Confirmed Defects Fixed & Verified (Stage H4 Hardening)
| # | Severity | Finding (`file:line`) | Remediation Applied & Verified |
|---|---|---|---|
| **H3-1** | **HIGH** | `_sm90_sa_col` (`_moe_sm90.py:75-87`) silently scrambled row-major `[sfa_ld, kb]` (`kb > 1`), truncated oversized `sa`, and passed `stride=(1,1)` for `kb == 1`. | Enforced exact `sa.numel() == kb * sfa_ld`, explicit rejection of row-major `[sfa_ld, kb]` (`kb > 1`), and `.as_strided((sfa_ld, 1), (1, sfa_ld))` for `kb == 1` (`[H4.5]` PASS). |
| **H3-2** | **HIGH** | Missing `sa`/`sw` numel & cross-device checks across Launchers 1–7 (`_moe_sm90.py`), and `K == 0` returned uninitialized `torch.empty` (leaving caller `out=` untouched). | Added strict cross-device and exact `sa`/`sw` shape/numel validation across all 7 launchers; `K == 0` now zeroes BF16 `y` and fills SwiGLU `dq=0, sd=1e-10/448` (`[H4.5]` PASS). |
| **H3-3** | **HIGH** | Device-side OOB on direct-op `e_id >= G` across Families 1–5 (`moe_gemm.py`), negative/oversized `masked_m[g]` in Family 1, and `Int32` `sa_g_base` overflow (`G * kb * m_cap >= 2^31`). | Added `(e_id >= 0) and (e_id < G_max)` in all 5 families (host-computed `G_max`, zero ABI change), clamped `vm` to `[0, M_DIM]`, and promoted `sa_g_base`/`sa_off` to `Int64` (`[H4.5]` + `memcheck` 0 errors). |
| **H3-4** | **HIGH** | Compiler UB: `shfl_bfly_{u32,f32,f32_w8,i32}` / `shfl_up_i32` (`common.py`) set `has_side_effects=False`; `mbar_{init,arrive_expect_tx,wait}` omitted `~{memory}` clobber. | Set `has_side_effects=True` on all 5 warp-shuffle helpers and added `~{memory}` clobber on all 3 mbarrier helpers; rebuilt all `117/117` cubins with **0 register increase** and **6/6 Gates PASS**. |
| **H3-5** | **MEDIUM** | `FSO_SWAP_BN=""` crashed `swap_bn_override()` (`_core/config.py:149`); `moe_layer_transient_bytes_sm90` accepted `hidden=0`/`inter=0` (`gemm/fp8.py:295`); dead cubin `moe_grouped_contig_64x64_s12_sm90` (`manifest_sm90.py:803`). | Guarded empty/invalid `FSO_SWAP_BN`, enforced positive `hidden`/`inter >= 128`, and removed dead `64x64_s12` cubin (`118 -> 117` cubins). |
| **H3-6** | **HIGH** | Verifier gaps (`verify_h3_sm90.py`): lacked FP64 OOD reference on contiguous ops, `N > 2048` (`grp_idx >= 1`) swizzle probe, `K=128`, Family 4 `s2_c2` odd-`K` 20× det, Family 5 & 2-CTA first-call Graph+mutated replay, and `compute-sanitizer --tool racecheck`. | Added `[H4.5]` in `tools/verify_h4_sm90.py` covering every single gap with fresh `secrets.randbits(31)` seed (**ALL PASS**), plus `compute-sanitizer` `memcheck` (**0 errors**), `synccheck` (**0 errors**), and `racecheck` (**0 hazards** on Families 1–4 & Family 5 DSMEM/TMA/`sAmax`/`sDQ`; the 4 lines reported on Family 5 `0x53d0..0x5400` vs `0x5510..0x5560` were verified via `cuobjdump --dump-sass` to be the PTX-valid split `BAR.ARV 2 / BAR.SYNC 2` + `BAR.ARV 3 / BAR.SYNC 3` producer-consumer `sUp` handshake, a known `racecheck` tool limitation on `BAR.ARV`). |
