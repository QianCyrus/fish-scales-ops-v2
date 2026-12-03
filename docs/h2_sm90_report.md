# Stage H2 Report — Isolated `sm_90a` (NVIDIA H200) Dense Block-FP8 GEMM

- **Branch**: `h200-h2-dense` (from `h200-h1-quant-glue` `09d8f06`)
- **Architecture**: Strictly isolated `kernels/sm90/` (zero imports from `kernels/sm120/` or `kernels/common/`), CuTe-DSL + offline AOT (`sm_90a`, CUDA 13.0) + TVM-FFI, zero runtime `cutlass` import, zero runtime NVRTC/JIT.
- **Public API**: 100% `fish-scales-ops 0.3.0` parity (`fso.dense.{prepare_weight, quantize_activation, linear}`, `linear_fp8`, `linear_qx`, `linear_bf16`, `FSO_BATCH_INVARIANT=1`, `FSO_SM90_DENSE_SPLITK`, `FSO_SM90_SPLITK_S`, `FSO_DISABLE_PDL=1`, Section-10 fused bias / erf-GELU / residual epilogue).
- **Hardware Reference**: NVIDIA H200 (`sm_90a`, 132 SMs, 60 MiB L2, 1980 MHz boost, 700 W TDP, FP8 peak `1979 TFLOP/s`, HBM3e spec `4.80 TB/s`, empirical Cold-L2 Copy-Floor `4.145 TB/s` = `86.4%` spec).

---

## 1. AOT Artifact & Gate Verification (`97/97` `sm_90a` Cubins)

| Family | Count | Highlights |
|---|---|---|
| Quant (`kernels/sm90/quant.py`) | 8 | `quantize_1x128_{lanes,fallback}`, `quantize_128x128`, grouped/sorted gather & SwiGLU requant |
| MoE Glue (`kernels/sm90/moe_glue.py`) | 11 | `moe_topk_from_logits` (`u16/f32`, `reg128/reg256`), `moe_build_{routing,sorted}`, `moe_combine` |
| Dense Normal (`kernels/sm90/dense_gemm.py`) | 25 | Persistent warp-specialized WGMMA (`16x160..256x128`, `c1x1/c2x1/c1x2` TMA multicast, `sSFB` SMEM, `setmaxnreg 40/232` & `24/240`, full `sD` deferred TMA store) |
| Dense Swap-AB `C=1` + Split-K `1-WG`/`2-WG` (`kernels/sm90/dense_gemm.py`) | 53 | 6 non-split-K `C=1`, 23 `1-WG` DSMEM split-K (`C=2..4`, 2-CTA/SM for `t16/t24`), 24 `2-WG` token-halves & weight-halves DSMEM split-K (`C=3..6`, `wh_t96` 2-set `setmaxnreg 40/224`) |
| **Total** | **97** | **ALL 6/6 Hardened Gates PASSED** (`STACK=0`, `LOCAL=0`, `UNWAITED=0`, `C7514=False`, zero `FENCE.VIEW.ASYNC` bypass) |

---

## 2. Key Architectural & Roofline Optimizations

1. **Dual-Set `wh_t96` (`setmaxnreg 40/224`, `NUM_THREADS=384`)**:
   - Enabled `TWO_SETS = WG_T <= 96` with `setmaxnreg` rebalance (`40` producer / `224` math regs) to eliminate the 168-reg ceiling on 288-thread CTAs (`STACK=0`, verified race-free with `compute-sanitizer --tool synccheck,racecheck`).
   - Cold-L2 `down_m96`: **`15.54 us -> 12.71 us` (`-18.2%`)**, flipping from `+9.8%` slower to **`-9.1%` faster than `0.3.0`** on official `dense_A` (`13.5 -> 12.2 us`), raising Copy-Floor MBU `40.9% -> 50.0%` and MFU `15.5% -> 19.0%`.
2. **Compact 3-Pass Fused Epilogue + 4-Wide Interleaved `__nv_erff` (`dense_erff_f32_x4`)**:
   - Diagnosed `+43.75%` Tower epilogue regression via SASS disassembly (`64x128_c2x1`: 10,681 lines / 64 inline `MUFU.EX2` copies = ~58 KiB epilogue blowing Hopper's 32 KiB L1 I-cache).
   - Redesigned into pre-K-loop cooperative `prefetch.L1` (bias) / `prefetch.L2` (residual) (strictly after `pdl_wait_fence()`) + 3 separate passes (Pass 1 batched parallel `LDG.E` bias, Pass 2 `sD`-staged single `unroll=1` `dense_gelu_erf_f32_x4` loop reducing `MUFU.EX2` `64 -> 4`, Pass 3 batched parallel `LDG.E` residual, with `256x128` cold odd-2B residual isolated to `sD` to hold `STACK=0`).
   - Slashed Tower 42-role median from `+43.75%` (worst `+146%`) down to **`+4.38%`** (`fso_epi` `+2.95%`), bringing overall 122-role `fso_epi_2b` median to **`-1.24%` faster than `0.3.0`**; `big M=2048` (`256x128`) `bias+res` dropped `98.66 -> 65.79 us` (faster than `0.3.0`'s `67.62 us`).
3. **Short-K Cluster & 1-WG Wide-N Dispatch Refinement (`_dense_sm90.py`)**:
   - Eliminated cluster barrier overhead on `K <= 1280` (`<= 10` k-blocks) and 1-WG wide-N (`64x160/192`) at `M > 512`, cutting Tower `fc1 M=364` **`-24.2%`** (`13.26 -> 10.05 us`), `M=533` (`18.09 -> 17.64 us`), and `M=1079` (`25.32 -> 25.09 us`) with zero collateral changes.

---

## 3. H200 Performance Results (Cold-L2, MFU & MBU)

### 3.1 Official 4-Step Dense Bench-Kit (`h2_v2_dense_pass4` vs `h0_030_pass2`)

| Suite | `bsfp8` Cells | Median Δ vs `0.3.0` | Decode (`M<=128`) | Prefill (`M>128`) | Wins | Best Win | Peak MFU (`1979 TF`) | Peak CF-MBU (`4.145 TB/s`) | Live Clock / Max Power |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `dense_A` (Qwen3-4B) | 95 | **`-1.94%`** | **`-4.54%`** | `+0.96%` | **63/95** | **`-22.79%`** (`down M=256`) | **67.6%** (`1337 TF`, Live ~72.0%) | **76.4%** (`3.17 TB/s`, 66.0% spec) | `1980` med / `1858` mean MHz, `706 W` (39.7% pwr-cap) |
| `dense_B` (Qwen3-30A3) | 34 | **`-3.51%`** | **`-9.49%`** | **`-0.27%`** | **24/34** | **`-22.19%`** | **61.6%** (`1218 TF`) | **53.2%** (`2.20 TB/s`, 45.9% spec) | `1980` med / `1949` mean MHz, `482 W` |
| `dense_C` (Qwen3.5-35A3) | 102 | **`-3.45%`** | **`-5.80%`** | **`-1.37%`** | **71/102** | **`-19.01%`** (`shared_gate_up M=256`) | **64.6%** (`1279 TF`) | **75.2%** (`3.12 TB/s`, 64.9% spec) | `1980` med / `1957` mean MHz, `501 W` |
| `mlp_fwd` (Qwen3-4B E2E) | 17 | **`-0.69%`** | **`-1.51%`** | `+1.08%` | **10/17** | **`-4.25%`** (`M=2048`) | — | — | `1980` med / `1921` mean MHz, `574 W` |
| **Combined GEMM** | **231** | — | — | — | **158/231 (68.4%)** | **`-22.79%`** | Standalone `down_m4096`: **70.0%** (`1384 TF`), `cubic_4096`: **70.6%** (`1397 TF`) | — | — |

### 3.2 Issue #12 Dense Matrix (`docs/h2_issue12_v2_{classes,roles}.jsonl` vs `docs/h0_issue12_030_{classes,roles}.jsonl`)

- **110 Classes**: `110/110` measured, `0` failed, `0` cold-L2 violations, `110/110` `fso_gemm == fso.dense.linear` byte-exact.
  - `fso_gemm` signed median Δ vs `0.3.0`: **`-3.00%`** (LLM 80 cells **`-4.49%`**, up to `-31.48%` on `llm_o M=416`; Tower 30 cells **`-1.27%`**, up to `-24.88%`).
  - `fso_chain` signed median Δ vs `0.3.0`: **`-1.66%`** (LLM **`-2.01%`**, up to `-29.50%`).
- **122 Roles**: `122/122` measured, `0` failed, `0` cold-L2 violations, `122/122` `fso_epi_2b == fso_epi` byte-exact.
  - `fso_today`: **`-1.45%`** (`llm -1.90%`, `tower -0.47%`).
  - `fso_epi`: **`-0.12%`** (`llm -1.80%`, `tower +2.95%`).
  - `fso_epi_2b`: **`-1.24%`** (`67/122` wins, `llm -4.23%` up to `-31.86%`, `tower +4.38%`; post-run `fc1` short-K fix further improves `fc1 M=364` `-24.2%`: `13.26 -> 10.05 us`).

### 3.3 Cold-Start & First-Call CUDA Graph Capture (`docs/h2_cold_start_v2_dense.json` vs `docs/h0_cold_start_030.json`)

- **Serving 12-bucket dense warmup + CUDA Graph capture**: **`0.73 s`** vs `0.3.0` **`26.61 s`** (**`36.4×` faster**, zero runtime compilation).
- **Single-shape first call**: `689–819 ms` vs `0.3.0` `873–1653 ms`.

---

## 4. Correctness, Adversarial KDA Audit & Remediation

- **Full Stage H2 Verifier (`tools/verify_h2_sm90.py`)**: **10/10 suites (`H2.1–H2.10`) PASSED** on H200:
  - Frozen `0.3.0` contracts: `test_fp8_quantization.py` (6/6), `test_dense.py`, `test_linear_qx.py`, `test_batch_invariance.py` (all 3 parts verbatim), `test_dense_v1.py` (`a–f`), `test_misaligned_x.py` (10/10, 322 refused / 374 accepted).
  - Section-10 exactness: `20 routes × 7 epilogue combos`, `bf16x + 2b`, odd-2B offset views, `-0.0` bias corner, double-rounding discriminator (`discrim=20`), 2 ms PDL producer hazard, 2-stream 200× concurrent Graph replay, `torch.compile(fullgraph=True)`, `FSO_DISABLE_PDL=1`, zero-cutlass first-call Graph capture.
  - Side-by-side bitwise parity vs `0.3.0`: **`50/50` `BI=1` & `50/50` default split-K 100% BIT-IDENTICAL (`max_rel = 0.00e+00`)**.
- **Independent NVlabs/kda Audit (`docs/hack-audit-sm90.md`)**:
  - **0 intentional cheats/hacks** across all 97 `sm_90a` cubins.
  - Fixed all **3 confirmed v2-introduced bugs** (`moe_topk_from_logits` `E<=256` `NaN` corruption, `quantize_1x128_fallback_sm90` `M=1` odd-`K` OOB crash, `moe_combine` `H=0` crash) — verified with `verify_h1_sm90.py` + `compute-sanitizer --tool memcheck` (`0 errors`).
  - Applied **KDA hardening**: `has_side_effects=True` on all 5 raw-pointer inline-ASM loads in `kernels/sm90/common.py`; strict `sx`/`sw` shape validation in `_dense_ops.py`; removed `FENCE.VIEW.ASYNC` bypass from Gate 6 `_audit_sm90_unwaited_releases`; added `[H2.10]` KDA suite (fresh seed, OOB rejection, `K>16384` FP64 OOD outlier bound, mutated CUDA Graph replay).
