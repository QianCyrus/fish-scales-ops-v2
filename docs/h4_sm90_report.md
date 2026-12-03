# Stage H4 Final Report — NVIDIA H200 (`sm_90a`) End-to-End Integration, KDA Hardening & Sign-Off

- **Branch**: `h200-h4-e2e` (stack: `h200-h0-poc` `0637797` → `h200-h1-quant-glue` `09d8f06` → `h200-h2-dense` `1a3c4e2` → `h200-h3-moe` `b761f9b` → `h200-h4-e2e`)
- **Architecture**: Strictly isolated `kernels/sm90/` (zero imports from `kernels/sm120/` or `kernels/common/`), CuTe-DSL + offline AOT (`sm_90a`, CUDA 13.0) + TVM-FFI (`117/117` cubins, zero dead cubins), **zero runtime `cutlass` import**, **zero runtime NVRTC/JIT**.
- **Public API Surface**: 100% `fish-scales-ops 0.3.0` parity (`['dense', 'moe', 'attention', 'compat', 'build_info']`; `59` op schemas, `85` signatures, `74/74` `arch_matrix_sm90.json` probes).
- **Hardware Reference**: NVIDIA H200 SXM5 (`sm_90a`, 132 SMs, 60 MiB L2, 1980 MHz boost, 700 W TDP, FP8 peak `1979 TFLOP/s`, HBM3e spec `4.80 TB/s`, empirical Cold-L2 Copy-Floor `4.145 TB/s` = `86.4%` spec).

---

## 1. Final `sm_90a` AOT Cubin Inventory & 6/6 Hardened Gates (`117/117` PASS)

| Stage / Family | Cubins | Gate 6 SASS & Resource Audit (`cuobjdump`) |
|---|---:|---|
| H1 Quant (`kernels/sm90/quant.py`) | 8 | `REG=32..54`, `STACK=0`, `LOCAL=0` |
| H1 MoE Glue (`kernels/sm90/moe_glue.py`) | 11 | `REG=28..60`, `STACK=0`, `LOCAL=0` |
| H2 Dense Normal + Swap-AB / Split-K (`kernels/sm90/dense_gemm.py`) | 78 | `STACK=0`, `LOCAL=0`, `UNWAITED=0`, `C7514=False` |
| H3 MoE Grouped WGMMA 5 Families (`kernels/sm90/moe_gemm.py`) | 20 | `STACK=0`, `LOCAL=0`, `UNWAITED=0`, `C7514=False` (dead `64x64_s12` removed) |
| **Total (`libfso_kernels_sm90a.so`)** | **117** | **ALL 6/6 Hardened Gates PASSED** (contract snapshot, frozen `test_public_surface`, tuning schema, routing lint, `cuobjdump` SASS stage-release audit) |

---

## 2. Stage H4 End-to-End & Full Contract Verification (`tools/verify_h4_sm90.py`)

All 5 Stage H4 verification suites (`[H4.1]`–`[H4.5]`) **PASSED** on the final hardened 117-cubin build on H200:

| Suite | Scope | Verdict & Evidence |
|---|---|---|
| **`[H4.1]` Live Arch Matrix** | `contracts/0.3.0/arch_matrix_sm90.json` | **74/74 EXACT MATCH** (`54 ok`, `20` exact-type refusals; all 5 attention MXFP8 refusals name `flash_attn_fwd`) |
| **`[H4.2]` All Frozen `0.3.0` H200 Contracts** | All **26 Category A + Category B** frozen test files (`31` runs) | **31/31 PASS**: `test_public_surface` (CUDA H200), `test_env_knobs`, `test_correctness`, `test_fp8_quantization`, `test_dense`, `test_dense_v1` (`--case a..f`), `test_linear_qx`, `test_cuda_graph`, `test_moe_router_topk`, `test_moe_routing_masked_ids`, `test_moe_routing_threads`, `test_moe_transient_bytes`, `test_moe_unified`, `attention/test_smoke`, `test_moe_sorted_sm90`, `test_fp8_contiguous_sm90`, `test_fp8_contiguous_swapab_sm90`, `test_moe_layer_determinism_sm90`, `test_moe_layer_padded_ids_sm90`, `test_batch_invariance` (all 3 parts verbatim), **`test_stage_release_sm90`** (`0/4000` diffs across 5-wave forced `128x24` swap-AB), `test_moe_layer_dispatch_sm90`, `test_fp8_contiguous_2wg_sm90` (13/13), `test_fp8_fused_fc1_sm90` (59/59), `test_fp8_fused_fc1_swapab_sm90` (250/250), and `test_misaligned_x` (all 16 `sm_90` cases across both default `contig` FC2 and `FSO_FC2_SWAP=1`: **701 refused / 451 accepted**; note `0.3.0`'s Blackwell `1x32` raw glue ops are intentionally absent from isolated `kernels/sm90/`) |
| **`[H4.3]` Full E2E Qwen3-MoE Transformer Block** | `qkv -> SDPA -> o_proj+bias+res -> router_topk -> routed MoE + shared gelu_erf MLP+res` | **PASS**: Eager `M={1,16,64}` vs FP32 ref (`cos = 0.9987..0.9996`), `M=512` finite; **mutated-input CUDA Graph replay** (`M={16,512}`) **BITWISE PASS**; **`torch.compile(fullgraph=True)`** (`M={16,512}`) **BITWISE PASS**; **`FSO_BATCH_INVARIANT=1`** (`M={16,64,512}`) **BITWISE M-INVARIANT PASS** |
| **`[H4.4]` Clean-Subprocess Packaging** | `sys.meta_path` blocker on `cutlass`, `cuda.bindings`, `nvrtc` after `import torch` | **PASS**: Zero forbidden modules imported by `fish_scales_ops` across full dense + epilogue + MoE decode/prefill + router + attention exercise; `build_info()` & `describe()` contracts match |
| **`[H4.5]` KDA Adversarial & Bug-Fix Probes** | Fresh `secrets.randbits(31)` seed (`248405925`), FP64 OOD, swizzle `N>2048`, first-call captures | **PASS**: `N=2176 / I=2176` (`grp_idx=1, last_n=1`) & `K=128` (`kb=1`) vs FP64 (`rel_l2 = 1.66e-3..1.68e-3`) + bitwise fused (`Family 1..5`); 6 OOD distributions vs FP64 bitwise fused; Family 4 `s2_c2` odd `K/128` (`{128,384,640,896}`) 20× determinism; zero-warmup first-call CUDA Graph + mutated replay on **Family 5 (`cluster=[2,1,1]`)**, **2-CTA/SM (`preferred_smem_carveout=100`)**, and **Family 2 (2-WG)**; all KDA bug-fix regressions (`_sm90_sa_col`, `sa`/`sw` numel, `K=0`, `e_id>=G`, `masked_m` clamp, `FSO_SWAP_BN=""`, `H=0`) |
| **`compute-sanitizer` (CUDA 13.0)** | All 5 MoE WGMMA families + Family 5 `tile_cnt >= 6` + OOB sentinels | **`memcheck`: 0 errors** · **`synccheck`: 0 errors** · **`racecheck`: 0 hazards** on Families 1–4 & Family 5 DSMEM/`sAmax`/`sDQ`/TMA (the 4 lines reported on Family 5 `0x53d0..0x5400` vs `0x5510..0x5560` were SASS-verified as the PTX-valid split `BAR.ARV 2 / BAR.SYNC 2` + `BAR.ARV 3 / BAR.SYNC 3` producer-consumer `sUp` handshake) |

---

## 3. Independent KDA Anti-Hack Audit & Hardening Summary (`docs/hack-audit-sm90.md`)

- **H1 + H2 Independent Audit (97 cubins)**: **0 intentional cheats/hacks**; fixed all **3 v2-introduced bugs** (`moe_topk` `NaN`, `quantize_1x128_fallback` `M=1` odd-`K`, `moe_combine` `H=0`) + hardened Gate 6 & `common.py`.
- **H3 MoE Independent Audit (21 cubins → 20 live cubins)**: **0 intentional cheats/hacks (`CLEAN`)**; fixed all **5 robustness/UB/validation findings** (`_sm90_sa_col` strict layout & `kb=1` stride, cross-device & `sa`/`sw` numel checks, `K==0` zero-fill, `shfl_bfly` `has_side_effects=True`, `mbar` `~{memory}` clobber, Family 1 `masked_m` clamp + `Int64` `sa_g_base`, all-5-family `e_id < G` OOB guard, `FSO_SWAP_BN=""`, `hidden=0`/`inter=0`, and removed dead `64x64_s12` cubin).

---

## 4. H200 Full-Stack Performance & Cold-Start Summary (`fish-scales-ops V2` AOT vs `0.3.0` NVRTC JIT)

### 4.1 Official H200 Bench-Kit (All 13 Steps: 4 Dense + 9 MoE)

| Domain / Suite | Scope | Median / Geomean Δ vs `0.3.0` | Wins | Peak MFU (`1979 TF`) | Peak Cold-L2 MBU (Spec `4.80` / Copy-Floor `4.145 TB/s`) |
|---|---|---:|---:|---:|---:|
| **H1 Quant & MoE Glue** (`h1_ab_bench_sm90.json`) | 60 micro-shapes | **1.04× faster** | — | — | Up to **92%+** CF-MBU |
| **H2 Dense — `dense_A` (Qwen3-4B)** | 95 cells | **`-1.94%`** med (`dec -4.54%`) | 63/95 | **67.6%** (`1337 TF`, ~72% live clk) | **66.0% / 76.4%** (`3.17 TB/s`) |
| **H2 Dense — `dense_B` (Qwen3-30A3)** | 34 cells | **`-3.51%`** med (`dec -9.49%`) | 24/34 | **61.6%** (`1218 TF`) | **45.9% / 53.2%** (`2.20 TB/s`) |
| **H2 Dense — `dense_C` (Qwen3.5-35A3)** | 102 cells | **`-3.45%`** med (`dec -5.80%`) | 71/102 | **64.6%** (`1279 TF`) | **64.9% / 75.2%** (`3.12 TB/s`) |
| **H2 Dense — `mlp_fwd` + Issue #12** | 17 + 232 cells | `mlp -0.69%`, classes **`-3.00%`**, `epi_2b -1.24%` | — | Standalone `cubic_4096`: **70.6%** (`1397 TF`) | — |
| **H3 MoE — All 9 Official Steps** (`h3_v2_moe_pass2`) | **139 cells** | **`-3.27%` geomean / `-2.18%` median** (**9/9 steps win** on both decode & prefill!) | **129/139 (92.8%)** | **33.5%** layer (`662.4 TF` @ `30a3 M=8192`, **`-11.4%`**; `-13.9%` best) | **82.9% / 96.0%** (`3978.5 GB/s` @ `30a3 M=64`) |

### 4.2 Post-Hardening Cold-L2 Spot-Check (117-Cubin Final `.so` vs `0.3.0`)

| Cell | `0.3.0` (`us`) | `fish-scales-ops V2` Hardened (`us`) | Δ vs `0.3.0` | Layer TF (Spec MFU) | Cold-L2 `w_bw` (CF MBU) |
|---|---:|---:|---:|---:|---:|
| `fso_30a3 M=1` | 20.09 | **20.10** | `+0.07%` | 3.8 TF (0.2%) | 1878.1 GB/s (45.3%) |
| `fso_30a3 M=64` | 150.82 | **149.34** | **`-0.98%`** | 32.4 TF (1.6%) | **3949.5 GB/s (95.3%)** |
| `fso_30a3 M=4096` | 577.34 | **511.98** | **`-11.32%`** | 604.0 TF (30.5%) | 1179.7 GB/s (28.5%) |
| `fso_30a3 M=8192` | 1054.19 | **935.63** | **`-11.25%`** | **661.0 TF (33.4%)** | 645.5 GB/s (15.6%) |
| `fso_35a3 M=1` | 17.70 | **17.42** | **`-1.53%`** | 2.9 TF (0.1%) | 1444.3 GB/s (34.8%) |
| `fso_35a3 M=32` | 134.47 | **132.68** | **`-1.34%`** | 12.1 TF (0.6%) | **3817.3 GB/s (92.1%)** |
| `fso_35a3 M=4096` | 522.65 | **467.85** | **`-10.48%`** | 440.6 TF (22.3%) | 1721.3 GB/s (41.5%) |
| `fso_35a3 M=8192` | 860.09 | **761.62** | **`-11.45%`** | **541.4 TF (27.4%)** | 1057.4 GB/s (25.5%) |

### 4.3 Cold-Start & Serving CUDA-Graph Capture (`docs/h3_cold_start_v2_all.json` vs `docs/h0_cold_start_030.json`)

- **Dense 12-bucket serving warmup + CUDA Graph capture**: **`0.75 s`** vs `0.3.0` **`26.61 s`** (**`35.5×` faster**, zero runtime JIT).
- **MoE 12-bucket serving warmup + CUDA Graph capture**: **`0.90 s`** vs `0.3.0` **`3.07 s`** (**`3.41×` faster**).
- **Single-shape cold first call**: Dense `685–796 ms` (vs `873–1653 ms`), MoE `703–773 ms` (vs `1434–1923 ms`, up to **`2.74×`** faster).

---

## 5. Stage 2 (H200 `sm_90a`) Completion Status

All public modules of `fish-scales-ops 0.3.0` (`dense`, `moe`, `attention`, `compat`, `build_info`) are **100% implemented, verified, KDA-audited, and beating `0.3.0` across all 13 official H200 benchmark suites** with zero runtime `cutlass`/NVRTC/JIT dependencies. Stage 2 (`H0 → H1 → H2 → H3 → H4`) is **COMPLETE**.
