# Stage H3 Report — Isolated `sm_90a` (NVIDIA H200) MoE Block-FP8 Grouped WGMMA

- **Branch**: `h200-h3-moe` (from `h200-h2-dense` `1a3c4e2`)
- **Architecture**: Strictly isolated `kernels/sm90/` (zero imports from `kernels/sm120/` or `kernels/common/`), CuTe-DSL + offline AOT (`sm_90a`, CUDA 13.0) + TVM-FFI, zero runtime `cutlass` import, zero runtime NVRTC/JIT.
- **Public API**: 100% `fish-scales-ops 0.3.0` parity (`fso.moe.{prepare_experts, layer, transient_bytes}`, `moe_layer_fp8_sm90`, `moe_layer_transient_bytes_sm90`, `MOE_SWAP_BLOCK_N_CASCADE`, `moe_swap_ab_block_n`, `moe_swap_ab_max_m`, `linear_fp8_grouped_{masked,contiguous,contiguous_2wg,contiguous_swiglu,contiguous_swapab,contiguous_swapab_pair,contiguous_swapab_swiglu}`, `FSO_FC2_SWAP`, `FSO_SWAPAB_{CTAS_PER_SM,SPLIT,EVICT_FIRST}`, `FSO_FC1_FUSED`, `FSO_BATCH_INVARIANT=1`).
- **Hardware Reference**: NVIDIA H200 (`sm_90a`, 132 SMs, 60 MiB L2, 1980 MHz boost, 700 W TDP, FP8 peak `1979 TFLOP/s`, HBM3e spec `4.80 TB/s`, empirical Cold-L2 Copy-Floor `4.145 TB/s` = `86.4%` spec).

---

## 1. AOT Artifact & Gate Verification (`118/118` `sm_90a` Cubins, `7396.4 KiB`)

Stage H3 adds **21 new MoE WGMMA cubins** across 5 families in `kernels/sm90/moe_gemm.py` (with Hopper PTX helpers in `kernels/sm90/common.py`), bringing `libfso_kernels_sm90a.so` to **118 cubins**:

| Family | Count | Cubins & Key Microarchitecture |
|---|---:|---|
| Quant (`kernels/sm90/quant.py`) | 8 | H1 (`1x128`, `128x128`, grouped/sorted gather & SwiGLU requant) |
| MoE Glue (`kernels/sm90/moe_glue.py`) | 11 | H1 (`moe_topk_from_logits`, `moe_build_{routing,sorted}`, `moe_combine`) |
| Dense GEMM (`kernels/sm90/dense_gemm.py`) | 78 | H2 (25 Normal + 53 Swap-AB / 1-WG & 2-WG Split-K) |
| **MoE Family 1 — Grouped Normal** (`moe_gemm.py`) | **4** | `moe_grouped_masked_{64x128_s8,128x128_s5}_sm90` (3D TMA `(m_cap, K/N, G)` fixing `0.3.0`'s 2D TMA cross-group overwrite when `m_cap % BM != 0`); `moe_grouped_contig_{64x128_s8,64x64_s12}_sm90` (`TWO_SETS` ping-pong, `K_CHUNK=4+2+peek`, `REG=211/255, 116/255`) |
| **MoE Family 2 — Contig 2-WG Gate/Up & SwiGLU** (`moe_gemm.py`) | **2** | `moe_contig_2wg_64x128_s4_sm90`, `moe_contig_2wg_swiglu_64x128_s5_sm90` (2 math WGs `[gate; up]`, `setmaxnreg 40/232`, `REG=168/168`, uniform-PC `math_bar.arrive_and_wait()`, single-acc + `peek` + `unroll=4`) |
| **MoE Family 3 — Contig Swap-AB** (`moe_gemm.py`) | **5** | `moe_contig_swapab_128x{16_s8_c1,16_s4_c2,32_s7_c1,32_s4_c2,64_s8_c1}_sm90` (runtime `w_cache_policy` `EVICT_FIRST`/`EVICT_NORMAL`; `c1` uses `TWO_SETS` + `K_CHUNK=4+2+peek`; `c2` uses `preferred_smem_carveout=100`, 1024B-aligned SMEM, no `setmaxnreg`, `REG=38/80` & `60/80`) |
| **MoE Family 4 — Contig Swap-AB Gate/Up & SwiGLU** (`moe_gemm.py`) | **7** | `moe_contig_swapab_pair_128x{16,32,64}_s4_c1_sm90`, `moe_contig_swapab_swiglu_128x{16_s5_c1,16_s2_c2,32_s4_c1,64_s4_c1}_sm90` (`s2_c2` compiles at `REG=58/80`) |
| **MoE Family 5 — Cluster 2×1×1 Split-Gate/Up Swap-AB SwiGLU** (`moe_gemm.py`) | **3** | `moe_contig_swapab_swiglu_split_64x{16_s8,32_s8,64_s6}_sm90` (`cluster=[2,1,1]`, double-buffered DSMEM peer amax exchange, `REG=48, 62, 117`) |
| **Total** | **118** | **ALL 6/6 Hardened Gates PASSED** (`STACK=0`, `LOCAL=0`, `UNWAITED=0`, `C7514=False` on all 118 cubins) |

---

## 2. Key Architectural & Roofline Optimizations

1. **`TWO_SETS` + `K_CHUNK=4+2+peek` Contiguous FC2 (`moe_grouped_contig_64x128_s8_sm90`) & `_sm90_fc2_swap` Default Switch**:
   - In `0.3.0`, `_sm90_fc2_swap(use_swap=False)` defaulted to `True` (`swapab64`) because `0.3.0`'s non-swap `contig64` lacked `TWO_SETS` ping-pong overlap.
   - Our `fish-scales-ops (V2)` `moe_grouped_contig_64x128_s8_sm90` (`TWO_SETS=True`, `K_CHUNK=4 + K_CHUNK=2 + peek` zero-latency mbarrier fast path) beats `0.3.0`'s best FC2 (`swapab64`) at **every single prefill shape** (`35a3 M=8192`: `244.5 vs 317.6 us`, **`-23.0%`**; `30a3 M=8192`: `293.4 vs 440.5 us`, **`-33.4%`**) while producing **100% bit-identical** layer outputs.
   - Combined with `moe_contig_2wg_swiglu_64x128_s5_sm90` (`-13.0%` faster than `0.3.0` at `M=8192`), switching `_sm90_fc2_swap(False)` default to `False` (keeping `FSO_FC2_SWAP=0/1` explicit overrides verbatim) lifted prefill across **20/20** Cold-L2 A/B shapes (`-0.7%` to **`-12.3%`**) with zero numerical delta.
2. **Ablation-Verified Pipeline Discipline**:
   - Verified empirically that 2-WG kernels (`2wg_swiglu`) perform best with **single-accumulator + `peek` + `unroll=4`** (two math WGs sharing one SM Tensor Core already hide FMA latency; `TWO_SETS` raised register footprint `128 -> 192` and regressed `+5.3%..+7.7%`).
   - Verified empirically that keeping `peek = pipe.consumer_try_wait(...)` in `K_CHUNK=4+2` loops recovers `+6%..+10%` over continuous 2-step blocking waits on both `contig64` and `swapab16/64`.
   - Upgraded `moe_contig_swapab_128x64_s8_c1_sm90` (`s6 -> s8` + `TWO_SETS` + `K_CHUNK=4+2+peek`), eliminating the prefill regression even when `FSO_FC2_SWAP=1` is explicitly requested.
3. **2-CTA/SM Offline AOT & Uniform-PC Sync Hygiene**:
   - Passed `preferred_smem_carveout=100` when `CTAS_PER_SM > 1` to keep offline AOT builds (`CUDA_VISIBLE_DEVICES=""`) strictly device-free while hitting full 2-CTA/SM occupancy on `s4_c2` and `s2_c2` decode kernels (`3,978.5 GB/s = 96.0%` Copy-Floor MBU).
   - Refactored `moe_contig_2wg_swiglu_64x128_s5_sm90` epilogue barriers to uniform PCs outside warp-group branches (`compute-sanitizer --tool synccheck`: **0 errors**).
4. **3D TMA Fix for `linear_fp8_grouped_masked`**:
   - Replaced `0.3.0` DeepGEMM's 2D flattened TMA descriptor with native 3D TMA `(m_cap, K/N, G)`, fixing `0.3.0`'s cross-group overwrite bug when `m_cap % BM != 0` while remaining 100% bit-identical to `0.3.0` whenever `m_cap % BM == 0`.

---

## 3. H200 Performance Results (Cold-L2, MFU & MBU)

### 3.1 Official 9-Step H200 MoE Bench-Kit (`h3_v2_moe_pass2` vs `h0_030_pass2`)

- **Overall (139/139 cells across all 9 steps)**: Geomean **`-3.27%`**, Median **`-2.18%`**, Wins **`129/139` (`92.8%`)**.
- **9/9 steps beat `0.3.0`** on Median, Geomean, Decode (`M <= 128`), **and** Prefill (`M > 128`).
- **GPU Telemetry (`clocks.csv`, 193 busy samples)**: SM clock **`1980 MHz`** median (`1955 MHz` mean), max power **`340.6 W`** (zero power/thermal throttling).

| Suite | Cells | Median Δ | Geomean Δ | Decode (`M<=128`) | Prefill (`M>128`) | Wins | Best Win | Worst Cell | Peak Layer TF (Spec MFU) | Peak Cold-L2 `w_bw` (Spec / CF MBU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fso_30a3` | 17 | **`-2.00%`** | **`-3.66%`** | **`-1.71%`** | **`-4.29%`** | **17/17** | **`-11.98%`** (`M=4096`) | `-0.19%` (`M=2`) | **662.4 TF** (**33.5%**) @8192 | **3978.5 GB/s** (**82.9% / 96.0%**) @64 |
| `fso_35a3` | 17 | **`-1.16%`** | **`-2.57%`** | **`-1.32%`** | **`-0.59%`** | **13/17** | **`-11.60%`** (`M=8192`) | `+0.69%` (`M=64`) | **542.3 TF** (**27.4%**) @8192 | **3823.8 GB/s** (**79.7% / 92.3%**) @32 |
| `fso_35a3_shared` | 17 | **`-0.80%`** | **`-1.94%`** | **`-0.58%`** | **`-0.84%`** | **16/17** | **`-9.18%`** (`M=8192`) | `+0.18%` (`M=1`) | **533.0 TF** (**26.9%**) @8192 | **3617.2 GB/s** (**75.4% / 87.3%**) @64 |
| `srv_skew_30a3` | 17 | **`-2.96%`** | **`-4.50%`** | **`-2.75%`** | **`-4.82%`** | **17/17** | **`-13.93%`** (`M=4096`) | `-1.12%` (`M=256`) | **658.0 TF** (**33.3%**) @8192 | **3965.3 GB/s** (**82.6% / 95.7%**) @32 |
| `srv_skew_35a3` | 17 | **`-1.24%`** | **`-2.72%`** | **`-1.13%`** | **`-1.43%`** | **14/17** | **`-12.89%`** (`M=8192`) | `+0.64%` (`M=64`) | **546.0 TF** (**27.6%**) @8192 | **3822.4 GB/s** (**79.6% / 92.2%**) @96 |
| `srv_padded_30a3` | 10 | **`-3.78%`** | **`-3.31%`** | **`-3.79%`** | **`-3.76%`** | **10/10** | **`-5.61%`** (`64,1`) | `-0.29%` (`8,8`) | 52.9 TF (2.7%) @512 | **3774.1 GB/s** (**78.6% / 91.1%**) @64 |
| `srv_padded_35a3` | 10 | **`-4.18%`** | **`-4.07%`** | **`-4.16%`** | **`-4.44%`** | **10/10** | **`-8.19%`** (`256,1`) | `-0.57%` (`256,64`) | 28.2 TF (1.4%) @512 | **3742.9 GB/s** (**78.0% / 90.3%**) @256 |
| `srv_ep2_30a3` | 17 | **`-2.73%`** | **`-4.01%`** | **`-2.18%`** | **`-3.96%`** | **16/17** | **`-12.18%`** (`M=4096`) | `+2.46%` (`M=2`, +0.46us) | **617.0 TF** (**31.2%**) @8192 | **3696.9 GB/s** (**77.0% / 89.2%**) @64 |
| `srv_ep2_35a3` | 17 | **`-2.13%`** | **`-2.96%`** | **`-2.13%`** | **`-2.36%`** | **16/17** | **`-9.20%`** (`M=4096`) | `+3.42%` (`M=2`, +0.66us) | **488.3 TF** (**24.7%**) @8192 | **3777.1 GB/s** (**78.7% / 91.1%**) @96 |
| **Combined** | **139** | **`-2.18%`** | **`-3.27%`** | — | — | **129/139 (92.8%)** | **`-13.93%`** | `+3.42%` (only 2 cells > +0.7%) | **662.4 TF (33.5%)** | **3978.5 GB/s (82.9% / 96.0% CF)** |

### 3.2 Selected `fso_30a3` & `fso_35a3` Roofline Progression

| Suite | `M` | `0.3.0` (`us`) | `fish-scales-ops V2` (`us`) | Δ vs `0.3.0` | Layer TFLOP/s (Spec MFU) | Cold-L2 `w_bw` (Spec / CF MBU) | `cos` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fso_30a3` | 16 | 103.77 | **100.47** | **`-3.18%`** | 12.0 TF (0.6%) | **3851.1 GB/s** (80.2% / **92.9%**) | 0.9979 |
| `fso_30a3` | 64 | 150.82 | **148.25** | **`-1.71%`** | 32.6 TF (1.6%) | **3978.5 GB/s** (82.9% / **96.0%**) | 0.9979 |
| `fso_30a3` | 1024 | 233.18 | **221.88** | **`-4.85%`** | 348.4 TF (17.6%) | 2722.1 GB/s (56.7% / 65.7%) | 0.9980 |
| `fso_30a3` | 2048 | 339.29 | **304.77** | **`-10.17%`** | 507.3 TF (25.6%) | 1981.8 GB/s (41.3% / 47.8%) | 0.9980 |
| `fso_30a3` | 4096 | 577.34 | **508.16** | **`-11.98%`** | 608.5 TF (30.7%) | 1188.6 GB/s (24.8% / 28.7%) | 0.9980 |
| `fso_30a3` | 8192 | 1054.19 | **933.67** | **`-11.43%`** | **662.4 TF** (**33.5%**) | 646.9 GB/s (13.5% / 15.6%) | 0.9980 |
| `fso_35a3` | 32 | 134.47 | **132.45** | **`-1.50%`** | 12.2 TF (0.6%) | **3823.8 GB/s** (79.7% / **92.3%**) | 0.9979 |
| `fso_35a3` | 2048 | 331.81 | **310.63** | **`-6.38%`** | 331.8 TF (16.8%) | 2592.5 GB/s (54.0% / 62.5%) | 0.9980 |
| `fso_35a3` | 4096 | 522.65 | **462.47** | **`-11.51%`** | 445.8 TF (22.5%) | 1741.3 GB/s (36.3% / 42.0%) | 0.9980 |
| `fso_35a3` | 8192 | 860.09 | **760.28** | **`-11.60%`** | **542.3 TF** (**27.4%**) | 1059.2 GB/s (22.1% / 25.6%) | 0.9980 |

### 3.3 Cold-Start & First-Call CUDA Graph Capture (`docs/h3_cold_start_v2_all.json` vs `docs/h0_cold_start_030.json`)

| Scenario | `0.3.0` (NVRTC JIT) | `fish-scales-ops V2` (AOT) | Speedup |
|---|---:|---:|---:|
| Single MoE first call (`moe_35a3_m1`) | 1434.48 ms | **773.01 ms** | **1.86×** |
| Single MoE first call (`moe_35a3_m64`) | 1595.67 ms | **767.42 ms** | **2.08×** |
| Single MoE first call (`moe_35a3_m1024`) | 1922.87 ms | **702.62 ms** | **2.74×** |
| Serving 12-bucket Dense warmup + CUDA Graph capture | 26.61 s | **0.75 s** | **35.5×** |
| Serving 12-bucket MoE warmup + CUDA Graph capture | 3.07 s | **0.90 s** | **3.41×** |

---

## 4. Correctness, Parity, Sanitizer & KDA Hardening

- **Full Stage H3 Verifier (`tools/verify_h3_sm90.py`)**: **ALL 4 SUITES (`H3.1–H3.4`) PASSED** on final cubins:
  - `[H3.1]` **11/11 Frozen `0.3.0` sm_90 MoE Contract Suites**: `test_moe_sorted_sm90`, `test_fp8_contiguous_sm90`, `test_fp8_contiguous_2wg_sm90` (13/13), `test_fp8_contiguous_swapab_sm90`, `test_fp8_fused_fc1_sm90` (59/59), `test_fp8_fused_fc1_swapab_sm90` (250/250), `test_moe_layer_dispatch_sm90` (default FC2 non-swap `== FC2=0 == FC2=1` bit-identical), `test_moe_layer_determinism_sm90` (20 eager runs + Graph replay), `test_moe_layer_padded_ids_sm90`, `test_moe_transient_bytes`, `test_moe_unified`.
  - `[H3.2]` **`linear_fp8_grouped_masked` Deep Check**: `m_cap={64,100,160}` (including non-multiples of `BM`) vs FP64 reference + mutated CUDA Graph replay bitwise pass.
  - `[H3.3]` **Side-by-Side Bitwise Parity vs `0.3.0`**: **`50/50` cells 100% BIT-IDENTICAL to `0.3.0`**.
  - `[H3.4]` **KDA Adversarial Probes**: zero-cutlass first-call CUDA-Graph capture, OOD distributions (`uniform`/`lognormal`/`sub-floor`/`zero`/`mixed`) bitwise `fused == unfused`, 2-CTA/SM non-divisible `K={384,640,896,1280,1536}` 15× determinism, empty `M=0`, single-expert, and 2-stream 100× concurrent Graph replay stress.
- **`compute-sanitizer` (CUDA 13.0)**:
  - `--tool memcheck --error-exitcode=1`: **0 errors** across all 5 MoE WGMMA families.
  - `--tool synccheck --error-exitcode=1`: **0 errors** across all 5 MoE WGMMA families.
