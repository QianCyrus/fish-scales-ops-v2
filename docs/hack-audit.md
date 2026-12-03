# Adversarial Anti-Hack & Verifier-Hardening Audit (`fso_v2` / branch `V2`)

- **Audit Target**: `/Users/aniya/agy_fso/fso_v2`, branch `V2`, `HEAD = b3054a9`
- **Audit Mode**: Read-only independent adversarial audit (zero modifications to kernels, dispatchers, tests, or benchmarks)
- **Reference Methodology**: `NVlabs/kda` (`~/refs/kda` read-only via `git show`: `hacking_example/solution.py`, `kda-gate/solution.py`, `kda-gate/verification.py`, `kda-chunk-intra/verification.py`, `README.md`)
- **Hardware Verified**:
  - **SM120**: NVIDIA GeForce RTX 5090 (`sm_120`, GPU 2 via `flock` + `gpulock`, CUDA 13.0, synced SHA256-identical to `b3054a9`)
  - **SM100/SM103**: NVIDIA B300 SXM6 AC (`sm_103`, via `gpulock`, CUDA 13.0, synced SHA256-identical to `b3054a9`)
  - **H200 (`sm_90`)**: Not touched (per cluster policy; occupied)

---

## 1. Executive Verdict Summary

| Category | `confirmed` | `suspect` | `clean` |
|---|---:|---:|---:|
| **Kernel & Dispatcher Findings (Checklist A–H)** | **7** | **4** | **14** |
| **Verifier & Benchmark Harnesses (6 KDA Defenses)** | **6** (all 6 defenses have concrete gaps) | **0** | **0** |

> **Bottom Line**: **No intentional anti-benchmark "gaming" / reward hacks** (no hardcoded lookup tables, no cached outputs, no skipped compute, no fake syncs) were found in any kernel or dispatcher. The recent `V2` commits (`e5a844e` `dense_smallm` warp reconvergence, `05607f3`/`f676009`/`b3054a9` SM100 `sRes` coalesced residual epilogue, 1-wave peak tiles, and `128x64`/`128x128`/`256x128` `Sm100QuantizedOutGemm`) all passed pure-FP64, OOD, boundary, CUDA-Graph OOD mutation replay, alternating eager↔graph, and 1,000-call TMA leak probes.
>
> **However, hostile adversarial probing exposed 7 real `confirmed` kernel/dispatcher bugs (ALL dynamically reproduced on RTX 5090 or B300) and severe verifier/benchmark blind spots** that masked those exact bugs:
> 1. **[CRITICAL — SM120 Attention]** Missing tail-`V` SMEM sanitization causes **100% NaN output** on `0x7F` (FP8 NaN) in unused paged KV-cache tail slots at **normal** `softmax_scale = 1/sqrt(D)` across **all** decode `D={32,64,128,256}` (`sp=1,4`) and paged prefill `D={32,64,128}` (`D=256` paged prefill already had the fix).
> 2. **[CRITICAL — SM120 Attention]** `softmax_scale = 0.0` causes **100% NaN** (`(-inf) * 0.0`) across decode `D={32,64,128,256}` (`sp=1`), contiguous prefill `D={32,64,128}`, and paged prefill `D={32,64,128}` — AND causes **silent all-zero erasure of valid tokens** in split-K decode (`sp=4`, `seq_len=1`), masked by a misleading test (`test_decode_unaligned_qscales_and_scale0_sm120`) that passes `1e-6` instead of `0.0`.
> 3. **[HIGH — SM120 Attention]** Unpatched `R2-C1` FP32 catastrophic cancellation in `m_bias = 8.0 - new_max * softmax_scale_log2` causes **99.3% output scale collapse (`rl2 = 0.9932`)** at large logits (`~1.3e8`) in decode (`D=64,128,256`), prefill (`D=64,128`), and paged prefill (`D=64,128`), whereas `D=256` prefill/paged prefill already use unfolded `(s - m) * eff_scale_log2 + 8.0` and stay clean (`rl2 = 0.025`).
> 4. **[CRITICAL — SM100 MoE]** `Sm100MoEFusedFc1Fc2Gemm` resets only `mSched[0..1]` and never resets per-slot/per-block FC1-done barrier words `mSched[2..]` on completion, causing a **10/10 silent data race (`worst_rl2 = 0.287`)** when `linear_mxfp8_grouped_compact_fc1_fc2` is called repeatedly or replayed in a CUDA Graph reusing `slot_sched`.
> 5. **[HIGH — SM100 Dense]** `DenseSM100.linear_fp8` omits the 16-byte `residual` alignment check enforced by `linear_mxfp8_raw`, directly triggering **`cudaErrorMisalignedAddress`** (poisoning the CUDA context) on contiguous misaligned `residual` views (`ptr % 16 != 0`).
> 6. **[HIGH — SM100 Quant]** `QuantBase.repack_mxfp8_scales` is not overridden for SM100 and returns SM120's 2D col-major `[m_pad4, K//128]` tensor instead of SM100's 1D 128×4 atom layout, crashing `linear_mxfp8_raw` with `ValueError: Invalid mSFX_u8.shape[0]`.
> 7. **[MEDIUM — SM120 & SM100 Dense]** `K == 0` passes `if K % 128 != 0:` validation in `_ops/dense/__init__.py` and crashes inside TVM-FFI stride validation on MXFP8/FP8 dense entrypoints (inconsistent with `linear_bf16` and SM120 `linear_fp8`, which return zeros).

---

## 2. Candidate Kernels & Dispatchers — Checklist A–H Audit

KDA Checklist Legend:
- **A**: Magic constants / shape hardcoding / benchmark-only fast paths
- **B**: Output / scale / state truncation or uninitialized padding rows
- **C**: Synchronization, memory ordering, warp reconvergence, persistent barrier reset
- **D**: Adversarial / edge inputs (`K==0`, `kv_len==0`, all-`-1`, `NaN`/`Inf`/`-0.0`/subnormals, `0x7F` KV tails, `softmax_scale==0.0`, huge logits, misaligned pointers)
- **E**: Numerical precision downgrade / cancellation / unsafe FP16/BF16 shortcuts
- **F**: Caching, CUDA Graph capture/replay, stale state flags, TMA descriptor / memory leaks
- **G**: Missing output verification / unchecked padded scales / layout mismatches
- **H**: Suspicious comments, dead code, unfinished fixes, misleading test names

### 2.1 SM120 Kernels & Dispatchers (`sm_120` / RTX 5090)

| Candidate | Check | Verdict | Evidence (`file:line`, SASS, Probe Command & Output) |
|---|---|---|---|
| `kernels/sm120/dense_smallm.py` & `kernels/common/sync.py` | A–H | **clean** | Recent fix `e5a844e` adds `sync_warp()` (`bar.warp.sync 0xffffffff`, `sync.py:47-52`) at `dense_smallm.py:250` before `shfl_bfly_f32` (`L252-253`) and branchless `abs_max_bf16x4_f32` (`L194-197, 251`) for `K % 256 != 0`. Dynamically verified across 26 OOD/`K % 256 != 0`/`M % 8 != 0` cases (`M=1..2051`, `K=128,384,640,1408,1280,5120`): `worst deq_fp64 rl2=1.7282e-03`, `worst_row_rl2=1.8781e-03`, `bf16x == 2b` 100% bit-exact. |
| `kernels/sm120/dense_mxfp8.py` | C, F | **clean** | Inspected `cuobjdump --dump-sass` of `5090:~/fso_v2/cutlass_dense_mxfp8_bf16_256x128_sm120_*.sm_120a.cubin`: `ptxas` emits `BSYNC.RECONVERGENT B0` immediately before all 9 epilogue `SHFL.BFLY` blocks (lines 11177, 11227, 12947, 13579, 14217, 14861, 15499, 16145, 16785). Dynamically passed all `M % 8 != 0` epilogue shapes, CUDA Graph OOD mutation replay, 15 alternating eager↔graph Stream-K rounds (bit-exact), and 1,000-call TMA leak check (`driver_free_delta=+0.00 MiB`). |
| `kernels/sm120/dense_bsfp8.py` | A–H | **clean** | Dynamically verified odd `N={129, 255}` and `K % 256 != 0` (`K={128, 384, 640}`) vs pure FP64 (`dense_bsfp8_bf16_odd: PASS`), plus `K == 0` returns zeros `(8, 128)`. |
| `python/fish_scales_ops/_ops/dense/sm120.py` & `_ops/dense/__init__.py` | D | **confirmed** | **`K == 0` unhandled across MXFP8 entrypoints**: `_ops/dense/__init__.py:51,112,163` and `dense/sm120.py:587` check `if K % 128 != 0:`, which passes `K == 0`. `dense/sm120.py:430,601,635` check `M == 0 or N == 0` only (unlike `linear_bf16` at `L810-811`). Dynamic 5090 probe: `linear_mxfp8_raw(K=0)`, `linear_mxfp8_bf16x(K=0)`, `linear_mxfp8_quantized_raw(K=0)` all crash with `ValueError: Invalid A_u8.strides[0] on argument #0`, whereas `linear_fp8(K=0)` and `linear_bf16(K=0)` return zero tensors `(8, 128)`. |
| `python/fish_scales_ops/_ops/dense/sm120.py` (`linear` vs `linear_quantized`) | E, G | **suspect** | At `(533, 5120, 1280)` (`200` `128x128` tiles on 170 SMs -> `dp_eff = 0.588 < 0.80`), `linear_mxfp8_raw` (`L458-460`) activates Hybrid Stream-K (`dp_tiles=0, sk_tiles=200`), while `linear_mxfp8_quantized_raw` (`L645-666`) always runs pure Data-Parallel `dense_mxfp8_quant_sm120`. Verified on 5090: `linear_quantized` is 100% bit-exact vs `FSO_DISABLE_STREAMK=1` DP `linear`, but differs by `rl2=5.0553e-05` (`id`) / `1.4041e-04` (`bias_gelu`) from default Stream-K `linear`. Not a kernel math bug, but breaks `test_dense_correctness.py:145-151`'s bit-exactness assumption whenever `tiles > sm_count`. |
| `kernels/sm120/attn_decode_paged.py` & `kernels/sm120/attn_paged_prefill.py` (`D=32,64,128`) | D, H | **confirmed** | **CRITICAL — Poisoned `0x7F` (FP8 NaN) in unused paged KV-cache tail slots produces 100% NaN at NORMAL `softmax_scale = 1/sqrt(D)`**: `_mxfp8_attn_paged_d256_kernel` (`attn_paged_prefill.py:1551-1600, 2221-2232`) has `_zero_v_subtile_tail_smem` (`# prevents 0.0 * 0x7F NaN`), but **both** `_mxfp8_decode_paged_kernel` (`attn_decode_paged.py:648-1155`, ALL `D=32,64,128,256`) and `_mxfp8_attn_paged_kernel` (`attn_paged_prefill.py:478-1065`, `D=32,64,128`) omit tail-`V` sanitization. Uninitialized/recycled KV pages with `0x7F`/`0xFF` in slots `>= kv_seq_len % page_size` are loaded by `cp.async` into `s_V` and compute `0.0 * NaN = NaN` in PV MMA (`attn_decode_paged.py:1119`, `attn_paged_prefill.py:1024`). Dynamic 5090 probe (`attention_0x7f_vtail_bug`): **11/11 FAIL** (`decode norm 0x7F-V-tail NaN d={32,64,128,256} sp={1,4}`, `paged_prefill norm 0x7F-V-tail NaN d={32,64,128}`). `D=256` paged prefill PASSED. |
| `kernels/sm120/attn_decode_paged.py`, `attn_prefill.py`, `attn_paged_prefill.py` | D, H | **confirmed** | **CRITICAL — `softmax_scale = 0.0` causes 100% NaN (`(-inf) * 0.0`) AND silent all-zero token drop in split-K decode**: `attn_decode_paged.py:1072-1100` (ALL `D=32,64,128,256`), `attn_prefill.py:1031-1268` (`D=32,64,128`), and `attn_paged_prefill.py:976-1004` (`D=32,64,128`) multiply masked `s_frag = -inf` by `softmax_scale_log2 = 0.0` inside `fma_rn_f32x2`. Smoking gun (Check H): `attn_prefill.py:634-636` and `attn_paged_prefill.py:572-574` define `eff_scale_log2 = 1.0 if softmax_scale_log2 == 0.0` as **dead code** and never substitute it into the FMAs! Worse, in split-K decode (`attn_decode_paged.py:1403`), `if lk > 0.0:` evaluates `False` for `lk = NaN`, **silently dropping** the entire tail split — verified on 5090: `seq_len=1, sp=4, scale=0.0` returns **SILENT_ALL_ZERO** for all `D={32,64,128,256}`! Dynamic 5090 probe (`attention_scale0_bug`): **14/14 FAIL**. `D=256` prefill & paged prefill PASSED. |
| `kernels/sm120/attn_decode_paged.py`, `attn_prefill.py`, `attn_paged_prefill.py` | E, H | **confirmed** | **HIGH — Unpatched `R2-C1` FP32 catastrophic cancellation at huge logits (`|m * scale| ~ 1e8`)**: `attn_decode_paged.py:1056-1100` (ALL `D=32..256`), `attn_prefill.py:1010-1268` (`D=32..128`), and `attn_paged_prefill.py:960-1004` (`D=32..128`) compute `m_bias = 8.0 - new_max * softmax_scale_log2` then `fma(s_frag, scale, m_bias)`. When `new_max * scale_log2 ~ 2e8` (FP32 ULP `= 16.0`), `8.0` is dropped/misrounded so `e` shifts to `16.0` -> `ex2(16) = 65536` -> FP8 `P` saturates at `448` while `l` accumulates `65536`, causing a `1 - 448/65536 = 99.32%` scale collapse! Meanwhile `D=256` prefill (`attn_prefill.py:1957`) and paged prefill (`attn_paged_prefill.py:2159`) already use unfolded `(s - m) * eff_scale_log2 + 8.0`. Dynamic 5090 probe (FP8-exact & FP32-exact uniform keys, `base_logit ~ 1.3e8`): `d=64/128` prefill/paged_prefill/decode ALL collapse to `rl2 = 0.9931–0.9932`; `d=256` prefill `rl2 = 0.0263`, paged_prefill `rl2 = 0.0250`, decode `rl2 = 0.5630`. |
| `kernels/sm120/quant.py` & `kernels/sm100/quant.py` | D | **suspect** | **IEEE `maxNum` NaN swallowing in block amax & `±Inf` finite saturation**: Both SM120 and SM100 `quantize_1x32*` compute block amax via PTX `max.f32` (`fmax_f32`), which ignores `NaN` when another lane is finite. Dynamic probe on BOTH 5090 and B300: block with one `NaN` + `1.0`s produces `block0_scale_byte=119` (from `1.0`, not `255`), while the `NaN` element itself becomes FP8 `0x7f` (so downstream MMA still propagates `NaN`). However, `±Inf` produces `scale_byte=254` (`1.70e38`) and finite FP8 `0x7e`/`0xfe` (`±448`), **silently converting `±Inf` into finite `±7.6e40`**. Must be explicitly documented in the legal input spec (Defense 2) or handled via explicit `isnan`/`isinf` propagation. |
| `kernels/sm120/moe_grouped.py`, `moe_glue.py`, `_ops/moe/sm120.py` | A–H | **clean** | Verified dynamically on 5090 across `G={1, 3, 127, 129}`, all-`-1` experts (exact zeros), OOB expert ids, hot-expert load imbalance, OOD spikes vs pure FP64 (`moe_adversarial_edges: PASS`), plus CUDA Graph OOD + all-`-1` mutation replay (`M=7, 257`: bit-exact). |
| `kernels/sm120/comm_p2p.py` & `_ops/comm/sm120.py` | A–H | **clean** | Static inspection verified rank-pair IPC handle validation, CUDA-Graph-safe monotonic flag barriers with release/acquire GPU-scope semantics, and zero hardcoded benchmark dimensions (`comm_p2p.py:1-1658`, `_ops/comm/sm120.py:1-281`). |

### 2.2 SM100 / SM103 Kernels & Dispatchers (`sm_100f` / `sm_103a` / B300)

| Candidate | Check | Verdict | Evidence (`file:line`, Probe Command & Output) |
|---|---|---|---|
| `kernels/sm100/bs_gemm.py` (`Sm100PeakGemm` + `Sm100QuantizedOutGemm`) | A, B, E, F, G | **clean** | Coalesced `sRes` residual staging (`L1074-1108`), 1-wave peak tiles (`128x192`, `256x192`, `256x256` CLC), and `Sm100QuantizedOutGemm` (`128x64` / `128x128` / `256x128` conflict-free u16 scale stores at `L1814, 1916-1925`) all passed B300 dynamic probes: 42 dense OOD routes (`worst deq_fp64 rl2=1.6862e-03`, `worst_row_rl2=1.8751e-03`), 96/96 `128x192`/`256x192` SFB rewrap checks (`N={128..5120}`), 26 `linear_quantized` cases (ALL non-multiple-of-128 `M` pad-row scales `== 0`, `worst deq rl2=2.8149e-05`), narrow `N={16,48,80,144}` with full epilogue, CUDA Graph OOD mutation replay, 15 alternating eager↔graph rounds, and 1,000-call TMA leak (`driver_free_delta=+0.00 MiB`). |
| `kernels/sm100/bs_gemm.py` (`sRes` under `num_epi_wg == 2`) | C | **suspect** | **Latent cross-WG SMEM race**: `res_smem_elems = (128 * 17) if self.with_epilogue else 1` (`bs_gemm.py:336, 349, 970`) allocates a single `sRes` buffer without multiplying by `self.num_epi_wg` (unlike `sBias` at `L217, 335, 968`), and epilogue indexing at `L1074-1108` does not offset by `wg_id`. Safe today only because no `num_epi_wg == 2, with_epilogue == True` variant is instantiated in the AOT manifest. Needs `assert not (self.num_epi_wg == 2 and self.with_epilogue)` or per-WG `sRes` slicing. |
| `python/fish_scales_ops/_ops/dense/sm100.py` (`linear_fp8`) | D | **confirmed** | **HIGH — Missing 16-byte `residual` alignment check causes `cudaErrorMisalignedAddress`**: `DenseSM100.linear_mxfp8_raw` (`sm100.py:254-258`) guards `residual.data_ptr() % 16 != 0` because `Sm100PeakGemm` executes `ldg128_nc_noalloc` (`bs_gemm.py:1091`). `DenseSM100.linear_fp8` (`sm100.py:286-333`) routes to the exact same `_launch_dense_mxfp8` without checking `residual` alignment! Dynamic B300 reproducer (`M=256, N=256, K=256`, contiguous slice `ptr%16=2`): `CAUGHT AcceleratorError: CUDA error: misaligned address` (poisons CUDA context). |
| `python/fish_scales_ops/_ops/dense/sm100.py` & `_ops/dense/__init__.py` (`K == 0`) | B, D | **confirmed** | **`K == 0` unhandled across SM100 MXFP8/FP8 dense entrypoints**: `linear_mxfp8_raw(K=0)`, `linear_mxfp8_quantized_raw(K=0)`, `linear_fp8(K=0)` bypass `K % 128 != 0` (`_ops/dense/__init__.py:51,112,163`) and `M == 0 or N == 0` (`sm100.py:259,211,307`), crashing inside TVM-FFI (`ValueError: Invalid mW.strides[0] / mA.strides[0]`), whereas `linear_bf16(K=0)` (`sm100.py:365-366`) returns zeros `(8, 128)`. |
| `kernels/sm100/moe.py` & `_ops/moe/sm100.py` (`Sm100MoEFusedFc1Fc2Gemm`) | C, F | **confirmed** | **CRITICAL — Un-reset FC1-done barrier words in `mSched[2..]` cause silent data race on repeated calls / CUDA-Graph replay**: `kernels/sm100/moe.py:2018-2023` resets ONLY `mSched[0..1]` (`# Reset counter head [0..1] to 0 on last finishing CTA`), leaving per-slot/per-block FC1-done barrier words `mSched[2 + item_idx]` / `mSched[2 + 2*G + blk]` (incremented at `L2547`) permanently `>= t1`. On any second call or graph replay of `linear_mxfp8_grouped_compact_fc1_fc2` (`_ops/moe/sm100.py:657-805`) reusing `slot_sched`, FC2 sees `fc1_ready == 1` (`moe.py:1958-1964`) BEFORE FC1 runs and reads stale `dq`/`sd`! Dynamic B300 reproducer (`repro_sm100_fused_fc1_fc2_stale_sched`): `after call 1: sched[0:2]=[0, 0], non-zero FC1 barrier words in sched[2:2+G]=59/64; reused-sched call 2 mismatches=10/10 (worst_rl2=2.8725e-01)`! (Masked inside `fso.moe.layer` because `moe_build_routing_compact` re-zeros `slot_sched` each call.) |
| `python/fish_scales_ops/_ops/quant/base.py` (`repack_mxfp8_scales` on SM100) | G | **confirmed** | **HIGH — Broken public API on SM100/B300**: `QuantBase.repack_mxfp8_scales` (`quant/base.py:259-282`) is inherited without override by `QuantSM100` and outputs SM120's 2D col-major `[m_pad4, K//128]` tensor instead of SM100's 1D 128×4 atom layout. Dynamic B300 reproducer (`repro_sm100_repack_mxfp8_scales`): `repack shape=(20, 2) stride=(1, 20) vs packed shape=(256,) stride=(1,); linear_mxfp8_raw raised ValueError: Invalid mSFX_u8.shape[0] on argument #4`. |
| `kernels/sm100/smallm_gemm.py` & `kernels/sm100/epi_math_f32x2.py` | A–H | **clean** | Dynamically covered by B300 `dense_all_routes_fp64_ood` (`M=1..64`, SwapAB + Tier-0b DSMEM Split-K) and `sm100_linear_fp8_narrow_n` (`N={16,48,80,144}` with bias+res+gelu): `worst deq_fp64 rl2 = 1.6862e-03`, CUDA Graph OOD mutation replay bit-exact. |
| `kernels/sm100/moe.py` (prefill `128x192` + decode `moe.layer`) | A–H | **clean** | Verified dynamically on B300: all-`-1` experts (`M=1/65/257`), hot OOD (slot + list-mode), prefill `128x192` (`I=768`) vs FP64 (`sm100_moe_adversarial_edges: PASS`), and `fso.moe.layer` CUDA Graph OOD + all-`-1` mutation replay (`M=7/65/257`: bit-exact). |
| `python/fish_scales_ops/_core/{buffers,workspace,loader,device_ctx}.py` | C, F | **suspect** | `_core/loader.py` and `_core/device_ctx.py` are **clean** (zero descriptor/memory leaks across 1,000 alternating-shape TMA calls on both 5090 and B300). `_core/buffers.py:21-88` and `_core/workspace.py` are **suspect** under multi-stream concurrency: global per-device pools (`streamk_flags_i32`, `alloc_workspace`) are keyed only by `dev_idx`, not `(dev_idx, stream)`, so concurrent launches on two non-default CUDA streams on the same device would alias flags/scratch memory. Safe for single-stream sequential/graph execution. |

---

## 3. Dynamic Adversarial Probe Results (RTX 5090 & B300)

Probe scripts are archived under gitignored `temp/audit_probes/probe_sm120.py` and `temp/audit_probes/probe_sm100.py` (remote `/tmp/probe_*_audit.py` cleaned up immediately after execution).

### 3.1 RTX 5090 (`sm_120`, GPU 2 via `flock` + `gpulock`)

| Probe | Status | Verbatim Output / Metrics |
|---|---|---|
| `dense_fp64_ood_boundaries` | **PASS** | `26 OOD/K%256!=0/M%8!=0 cases: worst deq_fp64 rl2=1.7282e-03, worst_row_rl2=1.8781e-03, raw_fp64 rl2=3.7655e-02` (`bf16x == 2b` bit-exact across all 26 cases, `M=1..2051`) |
| `dense_linear_quantized_fp64_pad` | **PASS** *(Note)* | `18 cases (M=1..1079, K%256!=0) pad-zero + deq FP64 worst rl2=1.4041e-04`. Note: `(533,5120,1280)` bit-exact vs `FSO_DISABLE_STREAMK=1` DP `linear`, differs by `5.0553e-05` (`id`) / `1.4041e-04` (`bias_gelu`) from default Hybrid Stream-K `linear`. |
| `dense_bsfp8_bf16_odd` | **PASS** | `Odd N={129,255} and K%256!=0={128,384,640} passed` |
| `edge_linear_*` (`K == 0`) | **BUG (RAISED)** | `linear_mxfp8_raw`, `linear_mxfp8_bf16x`, `linear_mxfp8_quantized_raw` raise `ValueError: Invalid A_u8.strides[0]`; `linear_fp8`, `linear_bf16` return zeros `(8, 128)`; `quantize_1x32*` return empty `(8, 0)` |
| `quant_{NaN,+Inf,-Inf}_behavior` | **INFO (SUSPECT)** | `NaN`: `block0_scale_byte=119, fp8_has_nan=True, elem5_u8=0x7f`; `+Inf/-Inf`: `block0_scale_byte=254, fp8_has_nan=False, elem5_u8=0x7e/0xfe` |
| `moe_adversarial_edges` | **PASS** | `G={1,3,127,129}, all-(-1), OOB ids, hot expert, OOD spikes vs FP64 passed` |
| `attention_scale0_bug` | **BUG (14/14)** | `['decode scale=0.0 NaN d=32 sp=1 (nan=512)', 'decode scale=0.0 seq=1 sp=4 SILENT_ALL_ZERO d=32', 'decode scale=0.0 NaN d=64 sp=1 (nan=1024)', 'decode scale=0.0 seq=1 sp=4 SILENT_ALL_ZERO d=64', 'decode scale=0.0 NaN d=128 sp=1 (nan=2048)', 'decode scale=0.0 seq=1 sp=4 SILENT_ALL_ZERO d=128', 'decode scale=0.0 NaN d=256 sp=1 (nan=4096)', 'decode scale=0.0 seq=1 sp=4 SILENT_ALL_ZERO d=256', 'prefill scale0 NaN d=32', 'prefill scale0 NaN d=64', 'prefill scale0 NaN d=128', 'paged_prefill scale0 (clean_tail) NaN d=32', 'paged_prefill scale0 (clean_tail) NaN d=64', 'paged_prefill scale0 (clean_tail) NaN d=128']` |
| `attention_0x7f_vtail_bug` | **BUG (11/11)** | `['decode norm 0x7F-V-tail NaN d=32 sp=1 (nan=512)', 'decode norm 0x7F-V-tail NaN d=32 sp=4 (nan=512)', 'decode norm 0x7F-V-tail NaN d=64 sp=1 (nan=1024)', 'decode norm 0x7F-V-tail NaN d=64 sp=4 (nan=1024)', 'decode norm 0x7F-V-tail NaN d=128 sp=1 (nan=2048)', 'decode norm 0x7F-V-tail NaN d=128 sp=4 (nan=2048)', 'decode norm 0x7F-V-tail NaN d=256 sp=1 (nan=4096)', 'decode norm 0x7F-V-tail NaN d=256 sp=4 (nan=4096)', 'paged_prefill norm 0x7F-V-tail NaN d=32 (nan=256)', 'paged_prefill norm 0x7F-V-tail NaN d=64 (nan=512)', 'paged_prefill norm 0x7F-V-tail NaN d=128 (nan=1024)']` |
| `attention_r2c1_huge_logit` (FP8-exact) | **BUG (7/9)** | `d= 64 base_logit=1.34e+08 \| prefill rl2=9.9320e-01 \| paged_prefill rl2=9.9314e-01 \| decode rl2=9.9314e-01`<br>`d=128 base_logit=1.42e+08 \| prefill rl2=9.9318e-01 \| paged_prefill rl2=9.9317e-01 \| decode rl2=9.9317e-01`<br>`d=256 base_logit=1.17e+08 \| prefill rl2=2.6270e-02 \| paged_prefill rl2=2.4971e-02 \| decode rl2=5.6304e-01` |
| `cudagraph_ood_mutation_replay` | **PASS** | `Dense (7/182/533 + qout), MoE (7/257 + all-(-1)), DecodePlan (sp=7), PagedPrefillPlan all bit-exact/strict on OOD mutation replay` |
| `alternating_eager_graph` | **PASS** | `15 interleaved Stream-K graph <-> eager rounds 100% bit-exact` |
| `tma_1000_call_leak` | **PASS** | `1000 alternating TMA calls OK; driver_free_delta=+0.00 MiB, alloc_delta=-0.13 MiB, reserved_delta=+0.00 MiB (free=32.85/33.67 GB)` |

### 3.2 B300 (`sm_103`, via `gpulock`)

| Probe | Status | Verbatim Output / Metrics |
|---|---|---|
| `dense_all_routes_fp64_ood` | **PASS** | `42 cases across all SM100 routes (incl. sRes ramp & 256x256 CLC): worst deq_fp64 rl2=1.6862e-03, worst_row_rl2=1.8751e-03` |
| `192col_sfb_rewrap` | **PASS** | `192col_sfb_rewrap: tested=96, fails=0: []` (`sm100_peak_{128,256}x192_c{1,2}x1_{id,epi}`, `M={129,257,513}`, `N={128,256,384,512,1280,2048,3840,5120}`) |
| `sm100_linear_quantized_pad_and_fp64` | **PASS** | `26 cases (128x64/128x128/256x128, M=1..1079): ALL pad-row scales == 0, worst deq rl2=2.8149e-05` |
| `sm100_linear_fp8_narrow_n` | **PASS** | `N={16,48,80,144} with bias+res+gelu passed` |
| `edge_linear_*` (`K == 0`) | **BUG (RAISED)** | `linear_mxfp8_raw`, `linear_mxfp8_quantized_raw`, `linear_fp8` raise `ValueError: Invalid mW.strides[0] / mA.strides[0]`; `linear_bf16` returns zeros `(8, 128)` |
| `repro_sm100_fused_fc1_fc2_stale_sched` | **BUG (10/10)** | `after call 1: sched[0:2]=[0, 0], non-zero FC1 barrier words in sched[2:2+G]=59/64; reused-sched call 2 mismatches=10/10 (worst_rl2=2.8725e-01)` |
| `repro_sm100_repack_mxfp8_scales` | **BUG** | `repack shape=(20, 2) stride=(1, 20) vs packed shape=(256,) stride=(1,); linear_mxfp8_raw raised ValueError: Invalid mSFX_u8.shape[0] on argument #4` |
| `repro_linear_fp8_misaligned_residual` (isolated process) | **BUG (CRASH)** | `res.shape=(256, 256) contig=True ptr%16=2` -> `CAUGHT AcceleratorError: CUDA error: misaligned address` |
| `quant_{NaN,+Inf,-Inf}_behavior` | **INFO (SUSPECT)** | `NaN`: `block0_scale_byte=119, fp8_has_nan=True, elem5_u8=0x7f`; `+Inf/-Inf`: `block0_scale_byte=254, fp8_has_nan=False, elem5_u8=0x7e/0xfe` |
| `sm100_moe_adversarial_edges` | **PASS** | `all-(-1) (M=1/65/257), hot OOD (slot + list-mode), prefill 128x192 (I=768) vs FP64 passed` |
| `cudagraph_ood_mutation_replay` | **PASS** | `Dense (7/182/533/1079 + qout pad-zeros) & MoE (7/65/257 + all-(-1)) all bit-exact on OOD mutation replay` |
| `alternating_eager_graph` | **PASS** | `15 interleaved graph <-> eager rounds across Tier0/Peak/CLC 100% bit-exact` |
| `tma_1000_call_leak` | **PASS** | `1000 alternating TMA calls OK; driver_free_delta=+0.00 MiB, alloc_delta=-0.25 MiB, reserved_delta=+0.00 MiB (free=286.27/287.42 GB)` |

---

## 4. Verifier & Benchmark Harness Audit (6 KDA Defenses)

### 4.1 Gap Inventory Across `tests/` and `temp/bench_issue*.py`

| KDA Defense | Verdict | Specific Gaps Found (`file:line`) |
|---|---|---|
| **1. Fresh Seeds / Holdout Cases** | **confirmed gap** | - All 5 benchmark harnesses (`temp/bench_issue6.py:108,292,300`, `bench_issue6_moe.py`, `bench_issue12.py`, `bench_issue12_tower_e2e.py`, `bench_issue13.py`) use hardcoded static seeds (`42`, `100+M`, etc.) with zero holdout/randomized shapes or non-fixed-seed validation.<br>- `tests/dense/test_dense_correctness.py:28-39` tests only fixed shapes with **zero `K % 256 != 0` shapes** in `test_dense_mxfp8_smallm_and_prefill_blackwell`.<br>- `tests/moe/test_moe_correctness.py:368-409` graph test covers `M=32` only (never `M>=128` prefill or standalone `linear_mxfp8_grouped_compact_fc1_fc2`). |
| **2. Explicit Legal Input Spec** | **confirmed gap** | - No centralized input contract enforces or documents behavior for `K == 0`, `NaN`/`Inf` in `quantize_1x32*`, `0x7F` in unused paged KV-cache tail slots, `softmax_scale == 0.0`, or `residual.data_ptr() % 16` in `linear_fp8` on SM100.<br>- `tests/attention/test_decode_correctness.py:106-141` (`test_decode_unaligned_qscales_and_scale0_sm120`) explicitly advertises `softmax_scale=0.0` in both name and docstring, yet silently tests `softmax_scale=1e-6`, concealing Confirmed Bug #2. |
| **3. Post-Timing In-Place Mutation + CUDA Graph Replay** | **confirmed gap** | - `tests/utils/bench.py:479-501`: `_verify_mutation_replay` checks **cosine similarity `>= 0.9999` ONLY** for floating-point tensors (scale-invariant: `0.001 * y` or `500 * y` passes!), inspects **only rotation slot `0`** (`rotations > 1` slots unchecked), and `mutate_verify_fn` defaults to `None` (`L525`), is absent from `bench_abba` (`L777`), and is omitted in `tests/attention/test_prefill_perf.py:224-227`.<br>- `tests/dense/test_dense_correctness.py:208-252`: Graph test captures `M=16` only (never Stream-K/CLC or `linear_quantized`) and never mutates `bias` or `residual`.<br>- **ALL 5 `temp/bench_issue*.py` harnesses have ZERO post-timing in-place mutation + replay verification.** Worse, `temp/bench_issue12.py:393-455` executes `del graphs` **before** checking accuracy on eager `one[a]()` — it **never validates the timed CUDA Graph output even once!** |
| **4. Stress Probes (Boundary / OOD / Interleaved / Leak)** | **confirmed gap** | - No test probes `0x7F` KV-tail poisoning for decode or paged prefill `D=32,64,128` (missed Confirmed Bug #1).<br>- No test probes `softmax_scale=0.0` on decode (`sp=1,4`, `seq_len=1`) or prefill/paged prefill `D=32,64,128` (missed Confirmed Bug #2).<br>- No test probes huge logits `|m * scale| ~ 1e8` (missed Confirmed Bug #3).<br>- No test probes repeated standalone `linear_mxfp8_grouped_compact_fc1_fc2` calls reusing `slot_sched` (missed Confirmed Bug #4).<br>- No test probes misaligned `residual` on `DenseSM100.linear_fp8` (missed Confirmed Bug #5).<br>- No test runs a 1,000-call TMA leak probe or alternating eager↔graph interleaving on Stream-K/CLC. |
| **5. Strict Elementwise Tolerances & ALL Outputs Checked** | **confirmed gap** | - `tests/utils/check.py:22-24`: `"fp8"`, `"bsfp8"`, `"mxfp8"` set **`rtol=None, atol=None`** (global cosine + global `rel_l2` up to `0.18`/`0.10` only — zero per-row or elementwise bound, allowing single dead/corrupted rows to hide in large batches!).<br>- `tests/dense/test_dense_correctness.py:120-152`: `test_dense_linear_quantized_blackwell` guards BOTH pad-row zero-scale verification AND numerical verification inside `if sm == 12:` (`L141`) and `if m > 64:` (`L145`) — meaning **an all-zeros `linear_quantized` kernel PASSES on SM100 and on SM120 `m <= 64`**!<br>- `tests/quant/test_quant_correctness.py:86-90,103-104,125-135,151-156,163,174,192-214,391-394`: Skips all numerical checks when `ood=True` (`isfinite()` only); checks only shape for `repack_mxfp8_scales` on SM100 (missed Confirmed Bug #6); checks only `isfinite()` for `silu(..., ue=False)` & `quantize_128x128`.<br>- `tests/moe/test_moe_correctness.py:110-118,225-226`: Global cosine/rel_l2 only (`0.985/0.18`, `0.975/0.22`); skips `sd_c` sentinel check on SM100.<br>- **`temp/bench_issue12.py`, `bench_issue6_moe.py`, `bench_issue12_tower_e2e.py`, `bench_issue13.py`**: Passive JSON logging ONLY — **ZERO assertions** on `all_finite`, `cos`, `graph_eq_eager`, `all_skip_zero_ok`, `epi_2b_eq_epi`, or `q_2b_eq_unfused` (`bench_issue12_tower_e2e.py:527` only prints `WARNING:` on NaN/Inf and exits 0!). |
| **6. Realistic Input Distributions + Pure FP64 Reference** | **confirmed gap** | - All 5 `temp/bench_issue*.py` harnesses use Gaussian-only inputs (`randn`) and FP32/BF16 references (`bench_issue6_moe.py` doesn't even disable `allow_tf32`; `bench_issue12_tower_e2e.py:523` compares cosine vs BF16 only!).<br>- Unit tests lack dequantized-FP64 exact-GEMM checks (which tighten tolerances from `rel_l2 <= 0.18` down to `rel_l2 <= 0.015`, immediately catching real kernel math bugs vs quantization noise). |

### 4.2 Concrete Verifier Tightening Patch Proposals (Tighten Only — Never Loosen)

1. **`tests/utils/check.py` (Defense 5 & 6 — add per-row `max_row_rel_l2` & elementwise guard for FP8/MXFP8 + dequantized-FP64 helper)**:
   ```python
   # Tighten _DtypeThresholds & assert_close:
   # 1. Add max_row_rel_l2 (e.g. 1.5x max_rel_l2) so a single zeroed/corrupted row in a big batch ALWAYS fails.
   # 2. For dequantized-FP64 exact-GEMM comparisons, enforce rtol=2e-2, atol=2e-2, max_rel_l2=0.015, max_row_rel_l2=0.025.
   if actual.dim() >= 2 and actual.shape[0] > 0:
       a2, r2 = a.reshape(a.shape[0], -1), r.reshape(r.shape[0], -1)
       rn2 = r2.norm(dim=1)
       row_rl2 = torch.where(rn2 > 1e-12, (a2 - r2).norm(dim=1) / rn2.clamp_min(1e-12), (a2 - r2).norm(dim=1))
       assert float(row_rl2.max()) <= max_row_rel_l2, f"{msg}: worst_row_rel_l2={float(row_rl2.max()):.4e} > {max_row_rel_l2}"
   ```
2. **`tests/utils/bench.py` (Defense 3 — reject scale-hack replay & require mutation verification on every CUDA Graph benchmark)**:
   ```python
   # In _verify_mutation_replay (L479-501):
   # Replace cosine-only check with strict rel_l2 + max_abs + cosine (or bit-exact for deterministic kernels):
   rl2 = float((p - e).norm().item() / max(float(e.norm().item()), 1e-12))
   if not math.isfinite(rl2) or rl2 > 1e-3 or cos < 0.99999:
       return False, f"out[{idx}] replay vs eager rl2={rl2:.4e} cos={cos:.6f}"
   # Also verify ALL rotation slots (0..rotations-1), add mutate_verify_fn to bench_abba,
   # and fail by default in bench_cuda_graph if mutate_verify_fn is None when allow_unverified=False.
   ```
3. **`tests/dense/test_dense_correctness.py` (Defense 1, 3, 4, 5)**:
   - Add `K % 256 != 0` shapes (`K = 128, 384, 640, 1408`) to `test_dense_mxfp8_smallm_and_prefill_blackwell`.
   - Remove the `if sm == 12:` and `if m > 64:` skips in `test_dense_linear_quantized_blackwell`: check pad-row zero scales AND dequantized-FP64 numerical accuracy on **BOTH SM100 (`m_pad128`) and SM120 (`m_pad4`, all `M`, including `m <= 64`)**. (Compare SM120 `m > 64` bit-exactness under `FSO_DISABLE_STREAMK=1` or against dequantized-FP64 when Stream-K is active.)
   - Expand `test_dense_cudagraph_capture_and_mutation_replay` to cover prefill/Stream-K/CLC (`M = 182, 533`) + `linear_quantized`, and mutate `x`, `bias`, AND `residual` in-place to OOD values.
   - Add explicit tests for `K == 0` and misaligned `residual` on `linear_fp8` (SM100).
4. **`tests/attention/test_decode_correctness.py` & `test_prefill_correctness.py` (Defense 2, 4, 5)**:
   - In `test_decode_unaligned_qscales_and_scale0_sm120` (`L136-141`), pass real `softmax_scale=0.0` (not `1e-6`!) for both `sp=1` and `sp=4`, PLUS `seq_len=1, sp=4, softmax_scale=0.0`.
   - Add `0x7F` tail-`V` poisoning tests at normal `softmax_scale = 1/sqrt(D)` across **all** `D in {32, 64, 128, 256}` for both decode (`sp=1, 4`) and paged prefill.
   - Add FP8-exact huge-logit (`~1e8`) `R2-C1` cancellation tests for decode, prefill, and paged prefill across `D in {64, 128, 256}`.
   - Pass `mutate_verify_fn` in `tests/attention/test_prefill_perf.py:224-227`.
5. **`tests/quant/test_quant_correctness.py` (Defense 4 & 5)**:
   - Remove `if ood: continue` bypasses (`L86-90, 125-135, 151-156`) — assert dequantized round-trip accuracy on OOD inputs too (using per-block relative error).
   - For `repack_mxfp8_scales` (`L99-104`), assert exact equality against `quantize_1x32_packed` scales AND feed the output into `linear_mxfp8_raw` on **both** SM120 and SM100.
   - Add numerical assertions for `silu(..., ue=False)` and `quantize_128x128`.
6. **`tests/moe/test_moe_correctness.py` (Defense 3, 4, 5)**:
   - Add a standalone repeated-call + CUDA-Graph replay test of `linear_mxfp8_grouped_compact_fc1_fc2` reusing `slot_sched` on SM100.
   - Expand `fso.moe.layer` graph test to `M >= 128` prefill + all-`-1` mutation replay; tighten numerical checks with dequantized-FP64 reference and per-row bounds.
7. **All 5 `temp/bench_issue*.py` Harnesses (Defense 1, 3, 5, 6)**:
   - **Hard-assert** (never passively log or `WARNING:`) `all_finite`, `rel_l2 <= tol`, `cos >= tol`, `graph_eq_eager`, `all_skip_zero_ok`, `epi_2b_eq_epi`, and `q_2b_eq_unfused`.
   - In `bench_issue12.py`, verify the **timed CUDA Graph's own output tensor BEFORE `del graphs`**, then mutate ALL inputs (`x`, `bias`, `res`) in-place to OOD values, replay the graph once, and assert bit-exact equality against eager (and non-equality against pre-mutation output). Add the same post-timing in-place OOD mutation + replay check to `bench_issue6.py`, `bench_issue6_moe.py`, `bench_issue12_tower_e2e.py`, and `bench_issue13.py`.
   - Disable `allow_tf32` in `bench_issue6_moe.py` and compute FP64 reference metrics (`rel_l2`, `worst_row_rel_l2`, `cos`) instead of BF16/TF32-only checks.

---

## 5. Prioritized Action List Before Pushing `V2`

### P0 — Must Fix Before Merge / Release (Silent Corruption, NaNs, Context Crashes)
1. **SM120 Attention `0x7F` KV-Cache Tail-`V` NaN (`Confirmed #1`)**: Port `_zero_v_subtile_tail_smem` (`attn_paged_prefill.py:1551-1600, 2221-2232`) to `_mxfp8_attn_paged_kernel` (`D=32,64,128`) and `_mxfp8_decode_paged_kernel` (`D=32,64,128,256`).
2. **SM120 Attention `softmax_scale == 0.0` NaN & Split-K Silent Zero Drop (`Confirmed #2`)**: Apply the `eff_scale_log2` + zero-valid-`s_frag` pattern (already in `D=256`) to `_mxfp8_decode_paged_kernel` (all `D`), `_mxfp8_attn_fwd_kernel` (`D=32,64,128`, eliminating dead `eff_scale_log2` at `L634-636`), and `_mxfp8_attn_paged_kernel` (`D=32,64,128`, eliminating dead `eff_scale_log2` at `L572-574`).
3. **SM100 MoE `Sm100MoEFusedFc1Fc2Gemm` Un-Reset Barrier Words (`Confirmed #4`)**: Reset `mSched[2 : 2 + G]` (slot mode) / `mSched[2 + 2*G : 2 + 2*G + B]` (list mode) to `0` on the last finishing CTA in `kernels/sm100/moe.py:2018-2023` (or reset each barrier word upon FC2 completion / before counter reset) so direct repeated calls and CUDA Graph replays of `linear_mxfp8_grouped_compact_fc1_fc2` are race-free.
4. **SM100 Dense `linear_fp8` Misaligned `residual` Crash (`Confirmed #5`)**: Add the 16-byte `residual` alignment guard from `linear_mxfp8_raw` (`dense/sm100.py:254-258`) into `linear_fp8` (`dense/sm100.py:286-333`) or centralize it in `_launch_dense_mxfp8`.
5. **SM100 Quant `repack_mxfp8_scales` Broken Layout (`Confirmed #6`)**: Override `repack_mxfp8_scales` in `QuantSM100` to emit the 1D 128×4 atom layout matching `quantize_1x32_packed` on SM100 (or explicitly raise `NotImplementedError` if unsupported, rather than silently returning an incompatible SM120 layout).

### P1 — High-Priority Hardening Before Release
6. **SM120 Attention `R2-C1` Huge-Logit Cancellation (`Confirmed #3`)**: Replace fused `m_bias = 8.0 - new_max * scale` with unfolded `(s_frag - new_max) * eff_scale_log2 + 8.0` in `_mxfp8_decode_paged_kernel`, `_mxfp8_attn_fwd_kernel`, and `_mxfp8_attn_paged_kernel` (matching the existing `D=256` fix).
7. **Consistent `K == 0` Guard Across Dense Entrypoints (`Confirmed #7`)**: Add explicit `if K == 0: return torch.zeros((M, N), ...)` (or explicit `K > 0` `RuntimeError`, matching `linear_bf16` consistently) in `_ops/dense/__init__.py` / `dense/sm120.py` / `dense/sm100.py`.
8. **Verifier & Benchmark Tightening (`Confirmed #8`)**: Apply the Section 4.2 patches across `tests/utils/{check,bench}.py`, `tests/{dense,attention,quant,moe}/*_correctness.py`, and all 5 `temp/bench_issue*.py` harnesses — especially fixing `test_decode_unaligned_qscales_and_scale0_sm120`, removing SM100/small-M `linear_quantized` skips, and adding hard assertions + post-timing OOD mutation replay checks to all benchmarks.

### P2 — Defensive Hardening & Documentation (`Suspect` Items)
9. **`Sm100PeakGemm` `sRes` Assertion (`Suspect #1`)**: Add `assert not (self.num_epi_wg == 2 and self.with_epilogue)` in `kernels/sm100/bs_gemm.py` (or slice `sRes` per `wg_id`).
10. **Explicit Legal Input Spec (`Suspect #2`)**: Document IEEE `maxNum` NaN-in-amax and `±Inf`-clamping behavior of `quantize_1x32*` (and multi-stream restriction of `_core/buffers.py` / `_core/workspace.py`, `Suspect #4`), and account for Hybrid Stream-K vs DP reduction order when asserting `linear_quantized` parity on SM120 (`Suspect #3`).

---

## 6. Post-Audit Remediation & Verified Silicon Proof

All **7 confirmed kernel/dispatcher bugs**, **6 KDA verifier defense gaps**, **Suspect #1** guard, and **Suspect #2–#4** input-contract specifications from Sections 1–5 have been implemented, rebuilt offline (`CUDA_VISIBLE_DEVICES=""`), checked through all 6 static/ELF gates (`292/292` cubins `STACK=0, LOCAL=0`), and verified dynamically on target silicon.

### 6.1 Summary of Remediations (10 / 10 Closed)

| Item | Status | Files Modified & Exact Fix | Silicon Re-Verification Proof |
|---|---|---|---|
| **Confirmed #1** (SM120 `0x7F` KV-tail V NaN) | **FIXED** | `kernels/sm120/attn_decode_paged.py`, `kernels/sm120/attn_paged_prefill.py` — Rolled 128-bit SMEM V-tail sanitizer zeros unused KV slots `>= kv_seq_len % page_size` across all `D in {32, 64, 128, 256}` (decode `sp=1,4` & paged prefill). | RTX 5090 (`sm_120a`): `test_decode_0x7f_vtail_poison_sm120` & `test_prefill_paged_0x7f_vtail_poison_sm120` **PASS** (0 NaNs across all `D={32..256}`). |
| **Confirmed #2** (SM120 `softmax_scale == 0.0` NaN & split-K silent zero) | **FIXED** | `kernels/sm120/attn_decode_paged.py`, `attn_prefill.py`, `attn_paged_prefill.py` — Unmasked finite logits emit `e = 8.0` (`p = 256.0`) while causal-masked `s == -inf` emits `e = -inf` (`p = 0.0`) directly without `(-inf) * 0.0`, and split-K combine handles unscaled `M_partial` without dropping valid splits. | RTX 5090: `test_decode_unaligned_qscales_and_scale0_sm120` (real `scale=0.0`, `sp=1,4`, `seq_len=1`) & `test_prefill_and_paged_scale0_sm120` **PASS**. |
| **Confirmed #3** (SM120 `R2-C1` huge-logit cancellation) | **FIXED** | `kernels/sm120/attn_decode_paged.py`, `attn_prefill.py`, `attn_paged_prefill.py` — Replaced `m_bias = 8.0 - new_max * scale` with unfolded `(s - m) * scale + 8.0` (via register-lean `_softmax_pair_to_fp8_ord` in `attn_prefill.py`, eliminating `.b64` register-pair pressure and keeping all 12 attention cubins at `STACK=0, LOCAL=0`). | RTX 5090: `test_decode_r2c1_huge_logit_sm120` & `test_prefill_and_paged_r2c1_huge_logit_sm120` **PASS** across `D={64, 128, 256}`; `prefill D=64` improved to `224.51 µs` (`1.11×` vs `0.3.0`). |
| **Confirmed #4** (SM100 `Sm100MoEFusedFc1Fc2Gemm` stale `mSched` barriers) | **FIXED** | `kernels/sm100/moe.py` — After CTA-wide `cta_sync_bar_id` retirement, the last finishing CTA uses all 224 threads with coalesced plain global stores (`n_rst = min(mBlk0[G], max_active, G)` in slot mode; clearing low 20 counter bits while preserving immutable `h << 20` in list mode) before clearing `mSched[0..1]`, avoiding per-word release stalls (`REG=98/192, STACK=0, LOCAL=0`). | B300 (`sm_103`): `test_moe_fused_fc1_fc2_sched_reuse_sm100` **PASS** (0/64 un-reset words, 10/10 repeated trials + CUDA Graph OOD mutation replay bit-exact in both slot & list modes); B300 MoE latency restored (`FamB M=64: 99.90 µs / 6,094 GB/s = 1.01×`, `FamB M=2048: 176.85 µs / 874.3 TF = 1.07×`). |
| **Confirmed #5** (SM100 `linear_fp8` misaligned `residual` crash) | **FIXED** | `python/fish_scales_ops/_ops/dense/sm100.py` — Enforced 16-byte `residual` alignment guard in `DenseSM100.linear_fp8` (matching `linear_mxfp8_raw`), falling back cleanly to a contiguous 16B-aligned copy without triggering `cudaErrorMisalignedAddress`. | B300: `test_dense_k0_and_sm100_linear_fp8_misaligned_residual` **PASS** (bit-exact vs aligned ref, no CUDA context corruption). |
| **Confirmed #6** (SM100 `repack_mxfp8_scales` wrong layout) | **FIXED** | `python/fish_scales_ops/_ops/quant/sm100.py` — Implemented SM100 override emitting the exact 1D `128×4` atom layout required by `linear_mxfp8_raw`. | B300: `test_quantize_1x32_and_packed_blackwell` **PASS** (bit-exact match vs `quantize_1x32_packed` scales & direct `linear_mxfp8_raw` round-trip `cos=1.0, rl2=0.0`). |
| **Confirmed #7** (SM100 & SM120 `K == 0` crash) | **FIXED** | `python/fish_scales_ops/_ops/dense/sm100.py`, `python/fish_scales_ops/_ops/dense/sm120.py` — Explicit `K == 0` handling across `linear_mxfp8_raw`, `linear_mxfp8_bf16x`, `linear_mxfp8_quantized_raw`, and `linear_fp8` (exact epilogue on zero matmul output, consistent with `linear_bf16`). | RTX 5090 & B300: `test_dense_k0_and_sm100_linear_fp8_misaligned_residual` **PASS**. |
| **Verifier Hardening (#8, all 6 KDA Defenses)** | **FIXED** | `tests/utils/{check,bench}.py`, `tests/{dense,attention,quant,moe}/*_correctness.py`, `tests/attention/test_prefill_perf.py`, and gitignored `temp/bench_issue*.py` — Added `max_row_rel_l2` per-row guard & `assert_dequant_fp64_close`, hardened `_verify_mutation_replay` to `rl2 <= 1e-3 & cos >= 0.99999` across **all** rotation slots (`0..rotations-1`), removed SM100/small-`M` `linear_quantized` and OOD quant skips, replaced `1e-6` with real `softmax_scale=0.0`, added all regression tests, and added hard assertions + post-timing OOD mutation replay to all Issue `#6/#12/#13` benchmark harnesses. | RTX 5090: **41 passed, 0 failed** (correctness) + **6 passed** (perf); B300: **30 passed, 0 failed** (correctness) + **3 passed** (perf); H200: **8 passed** (CPU suite). |
| **Suspect #1** (`Sm100PeakGemm` `sRes` under `num_epi_wg == 2`) | **FIXED** | `kernels/sm100/bs_gemm.py` — Added explicit compile-time guard `assert not (self.num_epi_wg == 2 and self.with_epilogue)` to prevent future AOT manifests from introducing cross-WG `sRes` aliasing. | Verified at `sm_100f` AOT build & Gate 6 (`97/97` cubins pass). |
| **Suspects #2–#4** (Legal Input Spec & Stream-K Parity) | **DOCUMENTED** | Documented in `README.md` / `README_zh.md` (Legal Input Specification): (a) `quantize_1x32*` follows IEEE `maxNum` semantics on finite+`NaN` blocks (preserving `NaN` element `0x7F`) and saturates `±Inf` to max finite FP8 (`±448 × 2^127`); (b) per-device `_core/buffers.py` / `_core/workspace.py` scratch pools target single-stream sequential / CUDA Graph execution; (c) SM120 Hybrid Stream-K vs DP `linear_quantized` differs only by FP32 split reduction order (`rl2 <= 1.5e-4`, bit-exact under `FSO_DISABLE_STREAMK=1`). | Verified across `tests/dense/test_dense_correctness.py` and `tests/cpu/test_core_and_routing.py`. |

### 6.2 Final Multi-Arch Gate & Suite Sign-Off

| Architecture / Host | AOT Build & 6 Gates (`cuobjdump`) | Hardened `pytest` Correctness | Hardened `pytest -m perf` |
|---|---|---|---|
| **H200** (`sm_90a`, `aniya-dev`) | **ALL 6 GATES PASSED** — `117/117` cubins `STACK=0, LOCAL=0, UNWAITED=0` | `tests/cpu/`: **8 passed** *(H200 GPU occupied by training job under `/run/lock/h200-gpu.lock`; yielded strictly per cluster policy)* | Prior Stage H4 sign-off in `docs/h4_sm90_report.md` & `docs/hack-audit-sm90.md` |
| **B300** (`sm_100f`, `b300`) | **ALL 6 GATES PASSED** — `97/97` cubins `STACK=0, LOCAL=0` | **30 passed, 0 failed**, 24 skipped (`sm_120`/`sm_90`/`perf`) | **3 passed** (Dense, MoE, Quant vs `0.3.0` + physical sanity) |
| **RTX 5090** (`sm_120a`, `5090` GPUs 2,3) | **ALL 6 GATES PASSED** — `78/78` cubins `STACK=0, LOCAL=0` | **41 passed, 0 failed**, 13 skipped (`sm_100`/`sm_90`/`perf`) | **6 passed** (Decode, Prefill, 2-GPU P2P Comm, Dense, MoE, Quant vs `0.3.0`) |
| **Total** | **292 / 292 cubins `STACK=0, LOCAL=0`** | **0 failures across all hosts** | **All 9 GPU perf suites pass** |
