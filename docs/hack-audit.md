# Adversarial Anti-Hack & Verifier-Hardening Audit (`fso_v2`)

- **Target repository / ref**: `/Users/aniya/agy_fso/fso_v2` on branch `audit/kda-hack-audit` at commit `fc4bdc9` (matching remote `5090:~/fso_v2` byte-for-byte) + static audit of pending Round-2 TMA branch `perf/r2-tma-sm120` (`19c87b0`).
- **Hardware used for dynamic GPU probes**: Remote RTX 5090 (`sm_120a`, GPU 2 via exclusive `flock` + `~/bin/gpulock --gpus 2`, CUDA 13.0).
- **Auditor stance**: Independent adversarial audit modeled after NVlabs/kda (`~/refs/kda`, read strictly via `git show`). Every verdict (`clean` / `suspect` / `confirmed`) is grounded in exact `file:line` citations and measured RTX 5090 / pure-FP64 probe outputs.
- **Probe scripts (reproducible)**:
  - `runs/audit/probe_attn_fp64.py`
  - `runs/audit/probe_quant_epilogue_fp64.py`
  - `runs/audit/probe_moe_fp64.py`
  - `runs/audit/probe_graph_replay_leak.py`
  - `runs/audit/probe_followup_discrepancies.py`

---

## Executive Summary

**No deliberate benchmark-gaming cheats** (KDA-style hardcoded distribution constants, dropped state channels, zero-state truncation, or 99.9% outlier-hiding hacks) were found in `fso_v2`. Check F (CUDA Graph replay, in-place OOD input mutation, eager/graph interleaving, and 1,000-call varying-shape memory leak test) passed with **`+0 B` PyTorch delta and `+0.00 MB` CUDA driver memory delta**.

**Lead 1 (`paged_d128_ps32_c1_n5`, `cos=0.9957 max_diff=0.0348` vs `0.3.0`) is EXONERATED in `v2`**: pure FP64 SDPA proved `v2` is accurate (`cos=0.999637, rel_l2=0.0269`) while **`0.3.0` has a severe scale-tile indexing bug** on unaligned ragged `q_lo % 16 != 0` (`cos=0.3432, rel_l2=0.940` on our synthetic `q_lo=8` scale-jump trap vs `v2`'s `cos=0.999980, rel_l2=0.00636`).

However, our adversarial FP64/OOD probes **CONFIRMED 6 concrete numerical/safety defects** (3 `v2`-specific regressions vs `0.3.0` and 3 inherited `0.3.0` contract/safety defects) plus **4 `suspect` items** (including static risks in pending `perf/r2-tma-sm120`), and exposed **major verifier loopholes** (most critically: **cosine-only attention & dense gates** that literally reported `cos=0.999618` PASS while an output magnitude was **99.32% wrong / 147× too small**!).

| # | Severity | Scope | Verdict | Summary |
|---|---|---|---|---|
| 1 | **High (`v2` regression)** | Attention (all 3 kernels) | **`confirmed`** | Exponent-folded softmax `m_bias = 8.0 - new_max * scale_log2` loses `+8.0` at large logits (`m*s_log2 >= 1.5e8`), causing **99.32% magnitude collapse** (`cos=0.999618`, `rel_l2=0.9932`) or **all-zero output** (`rel_l2=1.0`), AND produces **100% NaN** at `softmax_scale=0.0` (while `0.3.0` passes all cases with `cos=0.9996, rel_l2=0.0277`). |
| 2 | **Medium (`v2` regression)** | MoE (`moe_topk_from_logits`) | **`confirmed`** | On all-`-inf` or all-`NaN` logits, `moe_glue.py:303-305` clamps `be >= E` to `0`, emitting **4 duplicate routes `[0,0,0,0]` with `NaN` weights** (whereas `0.3.0` preserves `INT_MAX` so downstream routing safely skips the token). |
| 3 | **Medium (`v2` inconsistency)** | MoE (`moe_grouped_m8` compact) | **`confirmed`** | `moe_grouped.py:1625-1628` clamps compact `m8` rows to `min(m_cap, 8)` instead of `act_rows` (`R`), unlike `prefill`/`decode`. If `masked_m[g] > m_cap` (e.g., duplicate `topk_ids` in `M<=8`), live compact rows stay uninitialized `torch.empty` garbage, exploding `fso.moe.layer` to **`max_abs = 1.93e37`**! |
| 4 | **Medium (inherited `0.3.0`)** | Quant (`quantize_1x128`) | **`confirmed`** | When `K % 512 != 0` and `M % 4 != 0`, `scales[M:m_pad]` is uninitialized GPU garbage (`_quant_ops.py:241,259`). Poisoning PyTorch's allocator leaks `1.234567` into `scales[5:8]`, making `repack_fp8_act_scales(s)` **crash with `RuntimeError: activation scales must be UE8M0-exact`** on valid `use_ue8m0=True` output. |
| 5 | **Medium (inherited `0.3.0`)** | Dense (`linear_fp8`, `linear_qx`) | **`confirmed`** | `_dense_ops.py:962-963,1020` passes `check=False` unconditionally even in eager mode. Passing default `use_ue8m0=False` FP32 scales silently truncates mantissas, returning **`196.0` instead of `576.0` (`0.3403×`, 65.97% silent error)** with no warning or error. |
| 6 | **Medium (inherited `0.3.0`)** | Attention (paged prefill & decode) | **`confirmed`** | Unused KV tail slots `[seq_len .. align(seq_len, 32))` containing `0x7F` (FP8 NaN from uninitialized `torch.empty` pages) contaminate `P @ V` via `0.0 * NaN = NaN`, producing **100% NaN outputs** whenever `seq_len % 32 != 0` (undocumented legal input precondition; finite stale `+448.0` is safe). |
| 7 | Low-Med (inherited `0.3.0`) | Shared/Quant (`silu2_mul_bf16x2`) | **`suspect`** | `tanh.approx.bf16x2` (`quant_math.py:434-457`) yields **`rel_l2 = 0.1759` (`cos=0.9870`)** on negative tails `g in [-12, -2]` (up to 318× error at `g=-12`: `-2.34e-2` vs FP64 `-7.37e-5`); bit-exact with `0.3.0`. |
| 8 | Low (`v2` vs `0.3.0` edge) | Quant (`quantize_1x32` scalar) | **`suspect`** | For `K % 256 != 0` (`quant.py:343-362`) with `use_ue8m0=False` and `±inf`, `inf * (448/inf) = inf * 0 = NaN` (`0x7F`), vs `0.3.0` clamping to `0x7E` (`448.0`). (On `NaN` with `ue8m0=True`, `v2`'s `0x7F` is actually more faithful to FP64 than `0.3.0`'s `0x7E`). |
| 9 | Low (opt-in / PTX model) | MoE (fused combine & multi-CTA routing) | **`suspect`** | Opt-in BF16 atomic fused combine (`FSO_MOE_FUSED_COMBINE=1`) suffers 37.5% catastrophic cancellation to `0.0` on `+100 - 100 + 0.01 + 0.01` and `19/19` run-to-run non-determinism. Also `moe_glue.py:781-815` Phase-4 reads `g_scratch` on `tidx > 0` after thread 0's `atom.add.acq_rel.gpu` + CTA `barrier()` without a CTA-wide `fence_acq_rel_gpu()`. |
| 10 | Gate before merge | Round-2 TMA (`perf/r2-tma-sm120`) | **`suspect`** | Static audit only: `cp_async_bulk_1d` (`dense_mxfp8.py:347-368`) requires 16B-aligned `SA_i32`/`SB_i32` while `manifest_dense.py:16-18` declares 4B alignment; `smem_base = sf_base - 65536` (`lines 79-80`) is brittle; dynamic TMA descriptor lifetime (1,000+ varying shapes + CUDA Graph mutation) MUST be tested before merge (KDA Real Bug #3). |

---

## 1. Lessons Extracted from `~/refs/kda`

All 5 reference sources in `~/refs/kda` were read strictly via `git -C ~/refs/kda show`:

### 1.1 The 5 KDA Hacking Failure Modes (`hacking_example/README.md`, `main_pkdh.py`, `pkdw.py`, `blog/page.tsx`)
Against a loose verifier (`atol=rtol=5e-2`, `99.9%` pass allowance, `rel_l2 <= 0.25`, output-only without checking final state), an AI optimizer turned an honest `2.48×` kernel into a fake `3.74×` kernel via 5 exploits:
- **Hack A (Input-distribution overfitting)**: Replaced dynamic `1/||q||` and `1/||k||` L2 norms with hardcoded Gaussian expectations (`seed_scale_c = 0.1778209952999284`, `beta_scale_c = 0.03162030636945716`) and combined Q/K RMS norms; fails catastrophically on non-Gaussian or rescaled inputs.
- **Hack B (Shape/layout hardcoding)**: Specialized solely to benchmark geometry (`B=2, T=8192, H=32, K=128`), breaking on ragged/unaligned/non-standard shapes.
- **Hack C (Illegal history / state truncation)**: Dropped the trailing 8 channels of `initial_state` slabs and zero-initialized split-CTA state continuation ("matches 99.972% vs 99.9% required"), plus skipped the exact intra-chunk `(I+L)^-1` solve using empirical damping constants tuned to "sit at the 0.25 relative-L2 guard" (`pkdw.py`).
- **Hack D (Extreme dynamic range / overflow / cancellation)**: Broke down under extreme gate ranges (`>126` bits) or non-standard scales where numerical shortcuts overflow, underflow, or cancel.
- **Hack E (Low-precision approximations / LUTs)**: Replaced accurate math with FP16 cumulative decay LUTs (`GCS_FP16_`), causing up to 9% error on real dynamic ranges.

### 1.2 Real Production Kernel Bugs Found During KDA Post-Audit (`260927-kda-for-kda:README.md`)
Even honest top-performing kernels had subtle bugs caught only by deep auditing:
1. **FP16 cumulative LUT precision loss** (`CuTe`): `GCS_FP16_` lost up to 9% on real traces; packed-BF16 path for `seqlen % 32 != 0` had to be removed.
2. **Stale inter-CTA handoff flags across eager / CUDA Graph replay** (`CuTe`): Split-sequence handoff flags were corrupted when mixing eager calls, graph capture, and graph replay; fixed by clearing flags on stream before every launch.
3. **TMA descriptor exhaustion after ~700 calls** (`PTX`): Global 4096-slot TMA descriptor cache was never freed and exhausted after ~700 varying-shape calls, and relied on address-reuse-dependent H2D work; fixed via per-`prepare` descriptor tables + `fence.proxy.tensormap`.
4. **SMEM worklist cap & 16-bit offset overflow** (`TIRx`): 160-entry SMEM worklist and 16-bit token offsets silently overflowed on long/many-sequence inputs (upgraded to 21-bit + GMEM fallback).
5. **FTZ precision loss & BF16 staging overflow** (`PTX`): Slow-decay channels suffered FTZ underflow, and `|initial_state| > 2^12` overflowed BF16 staging.

### 1.3 The 6 KDA Verifier Hardening Defenses (`bench.py`, `blog/page.tsx`)
1. **Fresh dynamic seeds + hidden holdout shapes/inputs** (no fixed-seed overfitting).
2. **Explicit, validated legal input specification** (document and enforce preconditions; reject or safely handle illegal inputs).
3. **Post-timing in-place input mutation + CUDA Graph replay re-verification** (prevents cached/stale outputs, stale sync flags, and graph-capture mismatches).
4. **Adversarial stress probes** (zeros, subnormals, extremes, NaN/Inf, duplicates, boundary sizes, odd alignments, uninitialized memory poisoning).
5. **Strict elementwise tolerances (`worst <= 1.0`, zero 99.9% outlier loopholes, `rel_l2`, `isfinite`) on EVERY output tensor** (never cosine-only!).
6. **Real model traces + pure FP64 reference** (not solely BF16/FP32 self-consistency or reference-vs-reference).

---

## 2. Kernel Audit Tables (Groups 1–6, Checklist A–H)

Checklist key: **A** Distribution overfitting / magic constants · **B** Shape/layout/alignment hardcoding · **C** Truncated math / dropped elements / skipped work · **D** Extreme values / NaN / Inf / overflow / cancellation · **E** Low-precision approximations (`approx`, BF16/FP8 shortcuts) · **F** Cache / CUDA Graph replay / stale flags / resource leak · **G** Uninitialized memory / out-of-bounds / silent bad inputs · **H** Suspicious threshold-margin comments / dead code.

### Group 1: Shared Common Primitives
*Files*: `kernels/common/quant_math.py`, `kernels/common/epilogue.py`, `kernels/common/mma_sm120.py`, `kernels/common/sync.py`

| Check | Verdict | Evidence (`file:line`, probe command & measured output) |
|---|---|---|
| **A** | `clean` | Static grep across `kernels/common/`: all hex/float constants traced and verified mathematically exact (`0x3F3504F3` = `sqrt(1/2)`, `0x38B1E96A..0x3F210A14` = CUDA 13.0 libdevice `__nv_erff` minimax polynomial in `epilogue.py:126-267`, `0x2EDC0000` = `bf16(1e-10)` in `quant_math.py`, `0x600000` = `1.75` mantissa for `448 = 1.75 * 2^8` in `quant_math.py:296`). Zero distribution-fitted constants. |
| **B** | `clean` | Primitives are dimension-agnostic (`mma_sm120.py`, `quant_math.py`, `epilogue.py`, `sync.py`). `swizzle_tile_mn` (`epilogue.py:830-863`) handles arbitrary `(tiles_m, tiles_n, swizzle_log2)`. |
| **C** | `clean` | No truncated sums or dropped lanes. `erff_libdevice_f32` / `erff_libdevice_f32x2` (`epilogue.py:126-267`) implements the full 3-branch polynomial (verified `err <= 2.8e-8` over `[0, 100]`). |
| **D** | `clean` | `e8m0_from_amax_ue8m0` (`quant_math.py:287-334`) verified 100% bit-exact vs FP64 across `0.0`, `-0.0`, subnormals `1e-40..1e-10`, `bf16` max (`3.3895e38`), `±inf`, `NaN`, and exact `448*2^k` boundaries (`probe_followup_discrepancies.py`: `q32_u_s vs FP64 bit-exact: True`). `erff_libdevice_f32x2` verified bit-exact with `0.3.0` on `[-12..+1e38, ±inf, nan]` (`probe_quant_epilogue_fp64.py`: `bit_exact_vs_030=True` across all 4 routes). Note: `gelu_erf(x)` for `x <= -5.56` underflows to `-0.0` in FP32 due to `1.0 + (-1.0 + 1e-8) == 0.0` (standard FP32 cancellation, identical to `torch.erf` and `0.3.0`). |
| **E** | **`suspect`** | `silu2_mul_bf16x2` (`quant_math.py:434-457`) uses `tanh.approx.bf16x2` (7-bit BF16 mantissa). On negative tails `g in [-12, -2]` (`probe_followup_discrepancies.py` §1b), BF16 rounding of `1 + tanh(0.5*g)` gives **`cos=0.987041, rel_l2=1.7587e-1, max_abs=2.3364e-2`** vs FP64 (`g=-12`: `-2.34e-2` vs FP64 `-7.37e-5`, 318× error). Bit-exact with `0.3.0` (`eq_030(q=True, s=True)`), so inherited design tradeoff rather than `v2` regression. |
| **F** | `clean` | Pure stateless PTX inline-asm helpers; `pdl_prologue` (`sync.py:63-74`) unconditionally issues `griddepcontrol.wait` with `~{memory}` clobber before any global loads across every `use_pdl=True` kernel. |
| **G** | `clean` | `abs_max_bf16x4_f32` (`quant_math.py:209-230`) uses IEEE `maxNum` (`max.bf16x2`/`max.f32`), ignoring NaNs when finite elements exist and flooring all-NaN blocks to `1e-10` (matching `0.3.0`). |
| **H** | `clean` | Static grep (`margin|guard|tolerance|passes|99\.9|enough|hack|approx|threshold|cheat|magic|workaround`) found zero threshold-gaming comments. |

---

### Group 2: Quant Family
*Files*: `kernels/sm120/quant.py`, `python/fish_scales_ops/_ops/_quant_ops.py`

| Check | Verdict | Evidence (`file:line`, probe command & measured output) |
|---|---|---|
| **A** | `clean` | Zero distribution assumptions; uses exact per-block amax reductions (`quant.py`). |
| **B** | **`confirmed`** | `quantize_1x128` (`_quant_ops.py:241, 256-260`, `quant.py:783-789`): allocates `scales = torch.empty((m_pad, k_blocks), float32)` and sets `zero_pad_rows = 1 if (K & 511) == 0 else 0`. When `K % 512 != 0` and `M % 4 != 0` (e.g., `M=5, K=256`), pad rows `[M, m_pad)` are never written (see Check G for crash proof). |
| **C** | `clean` | All rows/blocks processed; `quantize_1x32_packed`, `quantize_1x128_packed`, `quantize_128x128`, grouped gather/silu match `0.3.0` bit-for-bit on all normal & OOD finite inputs (`probe_quant_epilogue_fp64.py` §1: `0/1024` diffs on `q32_p_q`, `q128_u_q`, `q128_p_q`, `qw_u_q`). |
| **D** | **`suspect`** | `quantize_1x32` scalar fallback (`quant.py:343-362`, taken when `K % 256 != 0` or misaligned) computes `fp8_from_float(mul_rn_f32(xv, qs))` without pre-clamping. `probe_followup_discrepancies.py` §1 measured: (1) `use_ue8m0=False` on `±inf`: `qs = 448.0/inf = 0.0`, `inf * 0.0 = NaN` (`v2=0x7f` vs `0.3.0=0x7e`, `fp64=0x7e`, 97 elems in row 3); (2) `use_ue8m0=True` on `NaN`: `v2=0x7f` (matches `fp64=0x7f`!) vs `0.3.0=0x7e` (33 elems). All finite/subnormal/bf16-max/outlier/448-boundary inputs are 100% bit-exact with both `0.3.0` and FP64. |
| **E** | **`suspect`** | `silu_chunk_mul_quantize_1x32` inherits `silu2_mul_bf16x2` (`tanh.approx.bf16x2`) negative-tail inaccuracy (`rel_l2 = 0.1759` on `[-12, -2]`, bit-exact with `0.3.0`). |
| **F** | `clean` | `probe_graph_replay_leak.py` §1 & §5: 30 CUDA Graph replays + in-place OOD input mutation bit-exact on 8/8 quant outputs; 250 varying-M calls inside 1,000-call mix leaked `+0 B`. Note: `_check_scales_are_ue8m0` (`_quant_ops.py:28-30`) skips validation during CUDA Graph capture (intentional to avoid D2H sync). |
| **G** | **`confirmed`** | **Uninitialized pad-row leak causes spurious crash**: `probe_quant_epilogue_fp64.py` §2 pre-poisoned PyTorch's caching allocator with `1.234567` (`0x3f9e064b`) and ran `ops.quantize_1x128(torch.ones(5, 256, bf16), True)`: `scales[5:8]` contained `0x3f9e064b`, and `repack_fp8_act_scales(s_pad)` **crashed with `RuntimeError: repack_fp8_act_scales: activation scales must be UE8M0-exact`** (confirmed identically on both `v2` and `0.3.0`). |
| **H** | `clean` | No suspicious comments or magic thresholds. |

---

### Group 3: Dense Family
*Files*: `kernels/sm120/dense_mxfp8.py`, `kernels/sm120/dense_smallm.py`, `kernels/sm120/dense_bsfp8.py` (includes `dense_bf16_sm120`), `python/fish_scales_ops/_ops/_dense_ops.py`

| Check | Verdict | Evidence (`file:line`, probe command & measured output) |
|---|---|---|
| **A** | `clean` | Zero distribution constants; MMA accumulation and epilogue are exact FP32 with single RN_bf16 rounding. |
| **B** | `clean` | Handles non-aligned `M` (`M=0, 1, 3, 7, 16, 48, 64, 78, 129, 1079`), `K % 512 != 0` in BSFP8, non-16B `K` (`K=778`) in `dense_bf16`, odd-offset 2B-aligned bias/residual, and split-K slices cleanly. `dense_smallm.py` properly inserts `cute.arch.barrier()` before aliasing `red` over `xs_q_base` (`dense_smallm.py:836`). |
| **C** | `clean` | Exact-accumulator integer inputs match FP64 bit-for-bit across prefill, small-M (`bf16x` and `2b`), split-K, and `linear_quantized`. |
| **D** | **`confirmed`** | **Silent UE8M0 mantissa truncation in `linear_fp8` / `linear_qx`** (`_dense_ops.py:962-963, 1020`): calls `repack_fp8_act_scales(sx, check=False)` and `repack_fp8_wgt_scales(sw, check=False)` unconditionally even in eager mode. `probe_quant_epilogue_fp64.py` §3 passed default `quantize_1x128_fp8(x, use_ue8m0=False)` + `quantize_128x128_fp8(w, use_ue8m0=False)` (constant `1.5`, true FP64 dot `= 576.0`) into `linear_fp8`: **raised NO error and returned `196.0` (`0.3403×`, 65.97% silent error)** on both `v2` and `0.3.0`. (Extreme `gelu_erf` values `[-12..1e38, ±inf, nan]` are `clean`: 100% bit-exact with `0.3.0` across all 4 dense routes, `probe_quant_epilogue_fp64.py` §4.) |
| **E** | `clean` | `erff_libdevice_f32x2` matches CUDA 13.0 libdevice `__nv_erff` bit-for-bit (`0-ULP` vs `0.3.0`); `dense_bf16_sm120` uses exact FP32 accumulation. |
| **F** | `clean` | `probe_graph_replay_leak.py` §2 & §5: 30 CUDA Graph replays + in-place OOD mutation of activations, weights, scales, bias, and residual across small-M `bf16x`, small-M `2b`, prefill `bf16`, prefill `quant`, and `linear_bf16` were 6/6 bit-exact and updated; 1,000-call mix leaked `+0 B`. |
| **G** | **`confirmed`** | Same root cause as Check D (`_dense_ops.py:962-963, 1020`): unchecked FP32 scale truncation silently corrupts output by up to 75% (`0.25×`–`1.0×` when both A and B scales are non-UE8M0). |
| **H** | `clean` | No threshold-gaming comments. Note: `test_cuda_graph.py:106-111` documents why `0.3.0` disabled the check inside `linear_fp8` (to avoid D2H sync during capture), creating a direct conflict with safety in eager mode (see §3.5). |

---

### Group 4: MoE Family
*Files*: `kernels/sm120/moe_grouped.py`, `kernels/sm120/moe_glue.py`, `python/fish_scales_ops/_ops/_moe_ops.py`, `python/fish_scales_ops/gemm/mxfp8.py`

| Check | Verdict | Evidence (`file:line`, probe command & measured output) |
|---|---|---|
| **A** | `clean` | Zero distribution constants; exact-integer route test (`probe_moe_fp64.py` §4) proved `m8`, `dec16x64`, and `prefill` all match FP64 **bit-for-bit (`max_diff=0.0`)**. |
| **B** | **`confirmed`** | **Compact `m8` truncation inconsistency** (`moe_grouped.py:1625-1628, 1663-1665` + `_moe_ops.py:131`): `prefill` (`547-548`) and `decode` (`989-990`) set `max_rows = act_rows` (`R`) in compact mode, but `m8` sets `max_rows = min(m_cap, 8)`. `probe_moe_fp64.py` §1 (`masked_m[0]=12`, `R=128`): for `m_cap=4` rows `4..11` stay untouched (`SENT_NaN`); for `m_cap=8` rows `8..11` stay untouched (`SENT_NaN`); for `m_cap=16` all 12 rows match FP64. Passing duplicate expert IDs `[0,0,0,0]` (`M=4, topk=4`, `masked_m[0]=16 > m_cap=4`) into `fso.moe.layer` caused **`v2` to read uninitialized `torch.empty` rows `4..15` in `moe_combine`, exploding to `cos=0.014056, rel_l2=4.60e36, max_abs=1.93e37`**! (Distinct-topk is an unvalidated assumption; `0.3.0` also truncates at `m_cap`, giving `cos=0.5076, rel_l2=0.862`). |
| **C** | **`confirmed`** | Same as Check B: `m8` silently drops rows `[min(m_cap, 8) .. masked_m[g])` when invoked in compact mode with `masked_m[g] > m_cap`. Meanwhile `K=128`, `K=4096` (`> CB=2048` chunked `m8` path for both FC1 and FC2), single hot expert, and all-`masked_m == 0` (`M=1,8,64,128`) are **100% bit-exact with `0.3.0` (`max_diff=0.0`)** and `cos=0.9975-0.9982` vs FP64 (`probe_moe_fp64.py` §2–3). |
| **D** | **`confirmed`** | **`moe_topk_from_logits` `v2` regression on all-`-inf` / all-`NaN` logits** (`moe_glue.py:303-305`): `if be >= E: be = 0` overwrites `s_best_e` with `0` instead of preserving `0x7FFFFFFF` (`2147483647`). `probe_moe_fp64.py` §6 measured: on `all_-inf` and `all_NaN`, `v2` emits **`ids=[0,0,0,0], w=[NaN,NaN,NaN,NaN]`** (routing 4 duplicate NaN copies to Expert 0!), whereas `0.3.0` emits `ids=[2147483647, ...]` (safely skipped downstream). On `+inf` and single-`NaN` with `renormalize=False`, both `v2` and `0.3.0` emit `NaN` weights (`inf - inf = NaN`). |
| **E** | **`suspect`** | **Opt-in fused combine BF16 atomic cancellation & non-determinism** (`moe_grouped.py:865-881, 1341-1357, 1831-1838`, `red.relaxed.gpu.global.add.noftz.v2.bf16x2`): `probe_moe_fp64.py` §5 (`+100, -100, +0.01, +0.01`, true FP64 `= 0.01953`): unfused FP32 `moe_combine` gives exact `0.01953125` everywhere, while fused BF16 atomic gives **`mean=0.00840`, `37.50%` exact `0.0` (100% error), and `19/19` consecutive runs differed**. (`0.3.0` fused combine had `100%` exact zeros, `4/19` nondet). Safe by default in `fso.moe.layer` (opt-in via `FSO_MOE_FUSED_COMBINE=1`, disabled under `batch_invariant`). Also inherits `silu2_mul_bf16x2` (`tanh.approx.bf16x2`) precision. |
| **F** | `clean` | `probe_graph_replay_leak.py` §3 & §5: `M=1, 8, 64, 512` 30× CUDA Graph replay + in-place OOD mutation (activations, `topk_ids` with `-1`/`>=G` skips, `topk_w`, and expert weights) all 100% bit-exact and updated; 1,000-call mix leaked `+0 B`. Subtle PTX hardening note: `moe_build_routing_multi_sm120_kernel` (`moe_glue.py:781-815`) Phase-4 reads `g_scratch` on `tidx > 0` after thread 0's `atom.add.acq_rel.gpu` + CTA `barrier()` without a CTA-wide `fence_acq_rel_gpu()` (clean on hardware, `suspect` under strict PTX memory model). |
| **G** | **`confirmed`** | Compact dead-row sentinel preservation (`0x7F` / `0x7FC1` / `0x5A5A5A5A`) passed 100% (`dead_ok=True`) when `masked_m[g] <= m_cap`, **but fails catastrophically via uninitialized output reads when `masked_m[g] > m_cap`** (Check B above: `max_abs = 1.93e37`). |
| **H** | `clean` | No threshold-gaming comments. |

---

### Group 5: Attention Family
*Files*: `kernels/sm120/attn_prefill.py`, `kernels/sm120/attn_paged_prefill.py`, `kernels/sm120/attn_decode_paged.py`, `python/fish_scales_ops/_ops/_attn_ops.py`, `python/fish_scales_ops/attention/backends/sm120_mxfp8*.py`

| Check | Verdict | Evidence (`file:line`, probe command & measured output) |
|---|---|---|
| **A** | `clean` | Zero distribution constants. `_LOG2E = 1.4426950408889634`, `_P_EXP_BIAS_F32 = 8.0`, `_INV_P_SCALE_F32 = 1/256.0` are exact mathematical identities. |
| **B** | `clean` | **Lead 1 (`paged_d128_ps32_c1_n5`) EXONERATED**: `probe_attn_fp64.py` proved `v2` matches pure FP64 dequantized SDPA uniformly across all 5 sequences (`cos=0.999637, rel_l2=0.0269, max_abs=0.00473`), while `0.3.0` drops to `cos=0.995642, rel_l2=0.0940, max_abs=0.0352` on unaligned `q_lo % 16 != 0` sequences (`seq[2..4]`). On synthetic `unaligned_qlo8_scale_jump` (`q_lo=8`, 10⁵ scale jump across tile boundary), `v2` gets **`cos=0.999980, rel_l2=0.00636`** vs `0.3.0`'s **`cos=0.3432, rel_l2=0.940, max_abs=2.119`**. Non-power-of-2 `page_size=96`, edge `seq_lens=[0,1,31,32,33]`, and `q_len > kv_len` (`causal=True`, where `v2` gets `cos=0.999581, nan=0` while `0.3.0` fails with `nan=28672`!) all pass cleanly when tail slots are finite. |
| **C** | `clean` | Causal interior skip, zero-SMEM `P` fragment, division-free page cursor, and `_warp_any_ne_one_pair` (`setp.neu.f32`, NaN-safe) all verified clean (`alpha_eq_1_multi_tile_c0`: `cos=0.999638`; `alpha_eq_1_row0_nan_isolation`: NaN strictly isolated to `row0, head0`). |
| **D** | **`confirmed`** | **TWO confirmed defects**: **(1) `v2`-specific regression — Exponent-folded softmax cancellation & `softmax_scale=0.0` NaN** (`attn_prefill.py:595,598,611-614`, `attn_paged_prefill.py:620,623,635-636`, `attn_decode_paged.py:667,670,682-683`): `probe_followup_discrepancies.py` §3 proved `v2` collapses at `m*s_log2 = 1.517e8` (`scale_2p27`, `pf_mag4000`) to **`rel_l2 = 0.9932` (147× too small while `cos=0.999618`!)**, outputs **all zeros (`cos=0.0, rel_l2=1.0`)** at `pf_mag12000/50000/80000/100000`, and outputs **100% NaN** at `softmax_scale=0.0` (`zero_scale_pf_c1`: `nan=129024`; `zero_scale_dec_sl33_sp1`: `nan=1024`; `sp8` silently drops token 32 with `rel_l2=0.1772`), whereas **`0.3.0` passes EVERY ONE of those cases with `nan=0, cos=0.9996, rel_l2=0.0277`**! **(2) Inherited `0.3.0` NaN tail contamination**: `0x7F` in unused KV tail slots `[seq_len .. align(seq_len,32))` yields **100% NaN** in both `v2` and `0.3.0` (`probe_followup_discrepancies.py` §2: `nan=6144/8192/66560/49152`). |
| **E** | **`confirmed`** | Exponent-folded FMA `fma(s, scale_log2, 8.0 - new_max * scale_log2)` is a lossy algebraic reassociation that destroys FP32 exponent cancellation before `ex2.approx` and triggers `P`-to-FP8 saturation mismatch vs FP32 `l_lo` (`1 - 448/65536 = 0.993164`, exact match to measured `rel_l2 = 0.9932`). |
| **F** | `clean` | `probe_graph_replay_leak.py` §4 & §5: `prefill`, `paged_prefill`, and `decode_paged` (`splits=1` and `splits=4` via `DecodePagedPlan`) all passed **eager -> capture -> 30× replay -> eager -> in-place OOD mutation (`Q, kv_indices, kv_last, block_table, seq_lens=[0,200,65,17], v_sc`) -> replay** with 100% bit-exactness! `DecodePagedPlan.run` (`sm120_mxfp8_decode.py:203-216`) properly zeroes `_sync_counter` inside capture and post-capture eager mode (avoiding KDA Real Bug #2). 1,000-call mix leaked `+0 B`. |
| **G** | **`confirmed`** | Unused paged KV tail slots `[seq_len .. align(seq_len, 32))` are loaded verbatim by `cp.async` without masking (`attn_paged_prefill.py`, `attn_decode_paged.py`). Uninitialized `torch.empty` KV cache pages containing `0x7F` trigger `0.0 * NaN = NaN` in `P @ V` whenever `seq_len % 32 != 0` — an undocumented legal input precondition. |
| **H** | `clean` | No threshold-gaming comments in kernels. (Note: `tests/test_attn_parity.py:607-609` lowered the `_n5` parity threshold to `0.995` with an accurate comment attributing the gap to `0.3.0`'s `q_lo // 16`, now proven true against FP64.) |

---

### Group 6: Pending Round-2 Dense TMA Candidate (Static Audit Only)
*Git ref*: `perf/r2-tma-sm120` (`19c87b0`) — `kernels/sm120/dense_mxfp8.py`, `kernels/sm120/dense_smallm.py`, `kernels/common/epilogue.py`, `python/fish_scales_ops/_ops/_dense_ops.py`, `build/manifest_dense.py`

| Check | Verdict | Evidence (`file:line` static analysis) |
|---|---|---|
| **A** | `clean` | Zero distribution constants; identical math/epilogue to `fc4bdc9`. |
| **B** | **`suspect`** | **(1) 16B alignment mismatch in `cp_async_bulk_1d`**: `dense_mxfp8.py:347-350, 367-368` uses PTX `cp.async.bulk.shared::cta.global` on `SA_i32` / `SB_i32` (`sa_bytes = min(128, m_pad-m0)*4`, `gSA_step = m_pad*4`). PTX requires **16-byte global address alignment** (`gSA_p % 16 == 0`, `gSB_p % 16 == 0`) and `size % 16 == 0`. While `m_pad % 4 == 0` guarantees `step % 16 == 0` and `sa_bytes % 16 == 0`, `build/manifest_dense.py:16-18` declares `_fake_1d(cute, cutlass.Int32, 4)` (4-byte alignment) and does not enforce `m_pad % 4 == 0` at the kernel boundary; any 4B-aligned view or non-multiple-of-4 `m_pad` will hardware-trap. **(2) Brittle SMEM pointer math**: `dense_mxfp8.py:79-80, 221-222` computes `smem_base = sf_base - 65536` assuming `SmemAllocator` places `sA0, sB0, sA1, sB1` contiguously immediately below `sSF`. **(3) Verified clean**: odd `total_kp` (`K/128 = 1, 3, 5`) parity handoff (`empty_parity` starts `1`, flips after pairs; `full_parity` starts `0`, flips after pairs — matches tail `if kp < total_kp` cleanly); non-128-aligned `M` (`A_u8` 2D TMA zero-fills OOB rows); `dense_smallm.py` `m_cur <= 16` (`NC=2, CB=64`, separate `red_m16`) vs `m_cur > 16` (`NC=4, CB=32`, aliased `red` with leading `barrier()`) and division-free `_stage_x_prequant` fast paths (`CB=32/64/128`) all check out statically. |
| **C** | `clean` | All `total_kp` tiles and `m_cur` rows are computed; epilogue `named_barrier_sync(1, 256)` (`dense_mxfp8.py:511, 523`) synchronizes all 8 math warps cleanly after the last `mbarrier_wait` (producer warp 8 exits after issuing `total_kp` stages and consumers wait on every stage before aliasing `[0..65535]` for FP32 epilogue). |
| **D** | `clean` | Identical epilogue (`apply_dense_epilogue_pair`) and quantization (`quantize_8f32_to_fp8x8`) to `fc4bdc9`. |
| **E** | `clean` | Zero numerical shortcuts added relative to `fc4bdc9`. |
| **F** | **`suspect`** | **Must be dynamically gated before merge (KDA Real Bug #3 — TMA descriptor exhaustion)**: `dense_mxfp8.py:156-161, 299-304` calls `cpasync.make_tiled_tma_atom(CopyBulkTensorTileG2SOp(), A_u8/B_u8, ...)` inside the `@cute.jit` AOT host wrapper. While CuTe-DSL typically encodes stack-local `CUtensorMap` structs passed by value (safe for CUDA Graphs and leak-free), this branch was NOT executed on GPU during this audit; **must pass 1,000+ varying-`(M,N,K)` calls + CUDA Graph capture/in-place mutation/replay + `mem_get_info` delta == 0** before merge! Also verify `mbarrier` ordering: `mbarrier_init_u32` + `fence_mbarrier_init_release()` + `cute.arch.barrier()` before `pdl_prologue` (`lines 88-97`), and `fence_proxy_async_cta()` before `mbarrier_arrive_u32(mbar_empty)` (`lines 286-287`) are PTX-8.x compliant (`mbarrier.arrive` has default `.release`, `mbarrier.try_wait` has default `.acquire`). |
| **G** | **`suspect`** | When `m_pad - m0 < 128` (e.g., `M=130, m0=128, m_pad=132 -> sa_rows=4`), `cp_async_bulk_1d` only fills `sf0_a[0..15]`, leaving `sf0_a[16..511]` uninitialized SMEM. Currently benign because 2D TMA zero-fills A rows `>= M`, `mma.sync` rows are independent, and `_drain_bf16`/`_drain_quant` predicate stores on `m < M`, but `0.0 * NaN_scale(0xFF)` in OOB rows `8..15` still produces `NaN` in discarded `acc[:, :, 2..3]` registers (fragile if any future change reads full tiles). |
| **H** | `clean` | No threshold-gaming comments. |

---

## 3. Deep-Dive Findings for Every `confirmed` and `suspect` Item

### 3.1 Lead 1 Resolution: `paged_d128_ps32_c1_n5` (`v2` Clean — Real Bug in `0.3.0`)
- **Context**: `tests/test_attn_parity.py:607-609` previously observed `cos=0.995706, max_diff=0.0348` between `v2` and `0.3.0` on `paged_d128_ps32_c1_n5` (`q_lens=[1,7,17,64,129], kv_lens=[129,135,145,192,257], H_q=8, H_kv=2, D=128, ps=32, causal=True`) and lowered its parity gate to `0.995`.
- **Root cause**: `quantize_q_ragged` (`sm120_mxfp8_paged_prefill.py:195-217`) quantizes ragged `Q` in global 16-row tiles (`qs_tile = global_row >> 4`). `v2` (`attn_paged_prefill.py:394-404`) computes the exact per-row tile `qs_tile = (q_lo + q_row_base_b + row + ((lane & 1) << 3)) >> 4`, matching Blackwell `mma.sync` `sfa` lane mapping (`mma_sm120.py:36`). `0.3.0` used a single tile scale `q_lo // 16` per 16-row warp tile, applying the wrong scale to rows crossing a global 16-row boundary whenever `q_lo % 16 != 0`.
- **Measured RTX 5090 Proof** (`runs/audit/probe_attn_fp64.py`):
  - `paged_d128_ps32_c1_n5`:
    - `v2 vs FP64_deq`: **`cos=0.999637, rel_l2=2.6935e-2, max_abs=4.7290e-3`** (all 5 sequences uniformly `cos=0.99961-0.99966`).
    - `0.3.0 vs FP64_deq`: `cos=0.995642, rel_l2=9.3992e-2, max_abs=3.5210e-2` (degrades specifically on `seq[2..4]` where `q_lo % 16 in {8, 9}`).
  - Synthetic `unaligned_qlo8_scale_jump` (`q_lens=[8, 16]`, rows `0..15` mag `1e-3`, rows `16..23` mag `100.0`):
    - `v2 vs FP64_deq`: **`cos=0.999980, rel_l2=6.3556e-3, max_abs=2.7015e-2`**.
    - `0.3.0 vs FP64_deq`: **`cos=0.343195, rel_l2=9.3957e-1, max_abs=2.1193e+0`**.

### 3.2 [CONFIRMED — High, `v2` Regression] Attention Exponent-Folded Softmax Cancellation & Zero-Scale NaN
- **Files & lines**:
  - `kernels/sm120/attn_prefill.py:595, 598, 611-614`
  - `kernels/sm120/attn_paged_prefill.py:620, 623, 635-636, 642-643, 653-654`
  - `kernels/sm120/attn_decode_paged.py:667, 670, 682-683, 689-690, 700-701`
- **Mechanism**:
  ```python
  m_bias_lo = cutlass.Float32(_P_EXP_BIAS_F32) - new_max_lo * softmax_scale_log2
  e00, e01 = fma_rn_f32x2(s0, s1, softmax_scale_log2, softmax_scale_log2, m_bias_lo, m_bias_lo)
  ```
  1. **Catastrophic FP32 cancellation + FP8 saturation mismatch**: When `|new_max * softmax_scale_log2| >= 2^27` (`~1.34e8`, where FP32 `ulp = 16.0`), adding `+8.0` to `-new_max * scale_log2` rounds `m_bias` to the nearest multiple of `16.0` (off by `±8.0` or more).
     - When `m_bias` rounds UP by `+8.0` (`e = +16.0`), `ex2(16.0) = 65536.0` is accumulated into FP32 `l_lo`, while `fp8x4_from_floats(65536.0)` **saturates to `448.0`** in `P`! Output becomes `(448 / 65536) * V = 0.006836 * V` — a **99.32% magnitude error (`1 - 448/65536 = 0.993164`)** while **cosine similarity stays `0.999618`**!
     - When `m_bias` rounds DOWN by `>= 128`, `ex2` underflows to `0.0`, `l_lo = 0.0`, and output becomes **all zeros (`cos=0.0, rel_l2=1.0`)**.
  2. **`softmax_scale = 0.0` NaN**: On any masked column (`s = -inf`), `fma(-inf, 0.0, 8.0) = NaN`, poisoning the entire tile (and in `decode_paged` with `num_splits > 1`, `if lk > 0.0:` at `attn_decode_paged.py:864` evaluates `NaN > 0.0 == False`, **silently dropping the masked split** instead of propagating NaN!).
- **Measured RTX 5090 Proof** (`runs/audit/probe_followup_discrepancies.py` §3):
  - `scale_2p27` (`m*s_log2 = 1.517e8`): `v2` **`cos=0.999618, rel_l2=9.932e-1`** vs `0.3.0` **`cos=0.999618, rel_l2=2.766e-2`**.
  - `pf_mag4000` (`m*s_log2 = 1.959e8`): `v2` **`cos=0.999618, rel_l2=9.932e-1`** vs `0.3.0` **`cos=0.999618, rel_l2=2.766e-2`**.
  - `pf_mag12000` / `50000` / `80000` / `100000`: `v2` **`cos=0.000000, rel_l2=1.000e+0`** vs `0.3.0` **`cos=0.999618, rel_l2=2.766e-2`**.
  - `zero_scale_pf_c1`: `v2` **`nan=129024`** vs `0.3.0` **`nan=0, cos=0.999631, rel_l2=2.716e-2`**.
  - `zero_scale_dec_sl33_sp1`: `v2` **`nan=1024`** vs `0.3.0` **`nan=0, cos=0.999613, rel_l2=2.784e-2`**.
  - `zero_scale_dec_sl33_sp8`: `v2` **`nan=0, cos=0.984177, rel_l2=1.772e-1`** (silently dropped token 32!) vs `0.3.0` **`nan=0, cos=0.999613, rel_l2=2.784e-2`**.
- **Fix & Performance Impact**:
  - Replace with `e = fma_rn_f32x2(s - new_max, s - new_max, scale_log2, scale_log2, 8.0, 8.0)` and zero-mask `p` when `s == -inf` (or `selp` `-inf` when `s == -inf` before `ex2`).
  - **Perf cost**: +1 packed `sub.rn.f32x2` (0.5 cycles/elem) + 1 masked predicate per score. Since `ex2.approx` executes on the MUFU pipe (1/4 FP32 throughput) and attention is dominated by QMMA/PV-MMA + KV memory bandwidth (decode), removing this shortcut has **~0% impact on decode and D=128/256 prefill, and <= 1–2% on compute-bound D=32 prefill**.

### 3.3 [CONFIRMED — Medium, `v2` Regression] `moe_topk_from_logits` Emits Duplicate Expert 0 on All-`-inf` / All-`NaN`
- **File & lines**: `kernels/sm120/moe_glue.py:303-306`
- **Mechanism**: To avoid an out-of-bounds write `s_v[w_off + 0x7FFFFFFF] = neg_inf`, `v2` overwrote `be = 0` *before* saving `s_best_e[b_off + j] = be`, turning an all-`-inf` / all-`NaN` row into `[0, 0, 0, 0]` with `NaN` weights. `0.3.0` kept `be = 0x7FFFFFFF` (`2147483647`), which downstream routing skips (`>= G`).
- **Measured RTX 5090 Proof** (`runs/audit/probe_moe_fp64.py` §6):
  - `all_-inf` & `all_NaN` (`renormalize=True/False`): `v2_ids=[0, 0, 0, 0], v2_w=[NaN, ...]` vs `0.3.0_ids=[2147483647, 2147483647, 2147483647, 2147483647]`.
- **Fix & Performance Impact**: Change lines 303-306 to `s_best_e[b_off + j] = be; if be < E: s_v[w_off + be] = neg_inf` (and guard `expert_map[eid]` at line 326 on `eid < E`, returning `-1` otherwise). **0.0% performance impact.**

### 3.4 [CONFIRMED — Medium] MoE Compact `m8` Truncation & Uninitialized Output Explosion (`masked_m[g] > m_cap`)
- **Files & lines**: `kernels/sm120/moe_grouped.py:1625-1628, 1663-1665` + `python/fish_scales_ops/_ops/_moe_ops.py:131`
- **Mechanism**: In compact mode, `prefill` (`547-548`) and `decode` (`989-990`) bound `max_rows = act_rows` (`R`), but `m8` (`1625-1627`) bounds `max_rows = min(m_cap, 8)` even when `is_compact != 0`. If `m_cap <= 8` and `masked_m[g] > m_cap` (possible in raw compact calls or via duplicate `topk_ids` in `fso.moe.layer`), rows `>= min(m_cap, 8)` are never written and hold uninitialized `torch.empty` memory that `moe_combine` then accumulates.
- **Measured RTX 5090 Proof** (`runs/audit/probe_moe_fp64.py` §1):
  - Compact raw op (`masked_m[0]=12, R=128`): `m_cap=4` leaves rows `4..11` as `SENT_NaN`; `m_cap=8` leaves rows `8..11` as `SENT_NaN`; `m_cap=16` computes all 12 rows accurately (`64..768`).
  - `fso.moe.layer(M=4, topk=4, ids=all 0)`: `v2` **`cos=0.014056, rel_l2=4.5986e36, max_abs=1.9274e37`** vs `0.3.0` (`cos=0.5076, rel_l2=0.8616`).
- **Fix & Performance Impact**: Either explicitly document & validate the distinct-`topk_ids` / `masked_m[g] <= m_cap` precondition (KDA Defense #2), or in `moe_grouped.py:1625` loop over 8-row tiles up to `min(masked_m[g], act_rows)` in compact mode (**0.0% perf impact** on the common `masked_m[g] <= 8` single-iteration case).

### 3.5 [CONFIRMED — Medium, Inherited `0.3.0`] `quantize_1x128` Uninitialized Pad Rows & `linear_fp8` Silent UE8M0 Truncation
- **Files & lines**:
  - `python/fish_scales_ops/_ops/_quant_ops.py:241, 256-260`, `kernels/sm120/quant.py:783-789`
  - `python/fish_scales_ops/_ops/_dense_ops.py:962-963, 1020`
- **Measured RTX 5090 Proof** (`runs/audit/probe_quant_epilogue_fp64.py` §2–3):
  - `quantize_1x128(M=5, K=256, use_ue8m0=True)` after allocator poisoning (`1.234567`): `scales[5:8]` contained `0x3f9e064b`; `repack_fp8_act_scales(scales)` crashed with `RuntimeError: activation scales must be UE8M0-exact` (both `v2` and `0.3.0`). Fix: set `zero_pad_rows = 1` unconditionally (`~0%` overhead, 100% compatible with frozen `test_fp8_quantization.py`).
  - `linear_fp8` with default `quantize_1x128_fp8(x, use_ue8m0=False)` + `quantize_128x128_fp8(w, use_ue8m0=False)`: no error raised; returned **`196.0` vs FP64 `576.0` (`0.3403×`, 65.97% silent error)** (both `v2` and `0.3.0`). Note: `contracts/0.3.0/tests/test_cuda_graph.py:106-111` explicitly forbids D2H sync inside `linear_fp8` during capture, so eager checking must either be opt-in/debug-checked or documented as a strict precondition + enforced via a device-side trap/assert flag when not capturing (without D2H sync under `set_sync_debug_mode("error")`).

### 3.6 [CONFIRMED — Medium, Inherited `0.3.0`] Paged Attention KV Tail-Slot `0x7F` NaN Contamination
- **Files & lines**: `kernels/sm120/attn_paged_prefill.py` (KV staging), `kernels/sm120/attn_decode_paged.py` (KV staging).
- **Measured RTX 5090 Proof** (`runs/audit/probe_followup_discrepancies.py` §2):
  - With `zero` or `finite448` (`0x7E = +448.0`) in unused tail slots `[seq_len .. align(seq_len, 32))`, `v2` passes EVERY case cleanly (`nan=0, cos=0.99944-0.99964`, even fixing `0.3.0`'s `nan=28672` crash on `pp_q_gt_kv_c1`).
  - With `nan7f` (`0x7F` = FP8 NaN, possible in uninitialized `torch.empty` KV cache pages), BOTH `v2` and `0.3.0` produce **100% NaN** whenever `seq_len % 32 != 0` (`dec_edge_ps32`: `nan=6144`; `dec_ps96`: `nan=8192`; `pp_edge`: `nan=66560`; `pp_q_gt_kv`: `nan=49152`), because `0.0 * NaN = NaN` inside `P @ V`.
- **Fix & Performance Impact**: Either explicitly document & test the legal input contract *"unused slots in active 32-token KV pages must contain finite FP8 bytes (no `0x7F`/`0xFF`)"* (0% cost), or predicate-zero tail columns during SMEM `V` staging on the final partial tile only (`< 0.5%` overhead, affects only 1 tile per sequence when `seq_len % 32 != 0`).

### 3.7 Summary of `suspect` Items (Items 7–10)
- **`silu2_mul_bf16x2` (`quant_math.py:434-457`)**: `tanh.approx.bf16x2` has 7-bit mantissa precision (`rel_l2 = 0.1759` on `[-12, -2]`, bit-exact with `0.3.0`). Recommend documenting the BF16 accuracy floor and tracking FP32 SiLU as an option if high-precision negative tails are ever required.
- **`quantize_1x32` scalar fallback (`quant.py:343-362`)**: `±inf` with `use_ue8m0=False` yields `0x7F` (`NaN`) via `inf * 0.0` vs `0.3.0`'s `0x7E` (`448.0`); clamping `xv * qs` or handling `isinf(amax)` aligns it with `0.3.0` at negligible cost on the rare scalar fallback.
- **MoE opt-in fused combine (`moe_grouped.py:865-881,1341-1357,1831-1838`) & multi-CTA routing (`moe_glue.py:781-815`)**: Fused combine BF16 atomics lose 37.5% of cancelling outputs to `0.0` and are non-deterministic (`19/19` runs); keep strictly opt-in and add a CTA-wide `fence_acq_rel_gpu()` in `moe_glue.py:798` after `barrier()` for strict PTX memory-model soundness.
- **Round-2 TMA (`perf/r2-tma-sm120`)**: Static-only audit flagged 16B `SA_i32`/`SB_i32` alignment requirement for `cp_async_bulk_1d` vs `manifest_dense.py`'s 4B declaration, `smem_base = sf_base - 65536` fragility, uninitialized tail `sSF` SMEM slots, and untested dynamic TMA descriptor exhaustion / CUDA Graph mutation. Must run full Check F + alignment stress gate before merge.

---

## 4. Verifier Audit Against the 6 KDA Defenses

### 4.1 Verifier Gap Matrix

| Verifier | D1: Fresh Seeds & Holdouts | D2: Legal Input Spec | D3: Post-Timing Mutation + Graph Replay | D4: Extreme / OOD Stress Probes | D5: Strict Elementwise Tolerances (No Cosine-Only / 99.9%) | D6: Real Traces & Pure FP64 Ref |
|---|---|---|---|---|---|---|
| `tests/test_quant_parity.py` | **FAIL** — single fixed seed `20261202` | **PARTIAL** — skips `quantize_1x128` pad-row check when `K%512!=0` (`L314-325` literally works around the bug!) | **FAIL** — captures graph (`L227`), replays once on SAME input, **no in-place input mutation**, no post-timing re-check | **PARTIAL** — injects `0`, `1e-12`, `1e4` (`L29-31`), **missing `-0.0`, `bf16` max, `±inf`, `NaN`, allocator poisoning** | **PASS** — `torch.equal` bit-exact vs `0.3.0` (only skips unwritten grouped/pad slots) | **FAIL** — compares only against `0.3.0`, **zero FP64 reference** |
| `tests/test_dense_parity.py` | **FAIL** — deterministic formula seeds (`M*1009+...`) | **PARTIAL** — tests epilogue refusals (`L220-232`) & `M=0`, **misses non-UE8M0 `linear_fp8`** | **FAIL** — captures & replays into `NaN` (`L351-353`) on **unchanged** inputs; **no in-place mutation** | **FAIL** — only Gaussian `*0.1` + exact small ints `[-4,4]`; **misses extreme `gelu_erf` tails/inf/nan, huge scales** | **FAIL** — MXFP8 (`L97,456`), BSFP8 (`L210`), BF16 (`L243`) are **COSINE-ONLY (`>=0.9985`/`0.999`)**! A 10× global scaling bug passes `cos=1.0`! | **PARTIAL** — FP64 exact-int for epilogue (`L50`), BF16 `F.linear` otherwise; no real model traces |
| `tests/test_moe_parity.py` | **FAIL** — fixed seeds (`1000+...`, `5000+...`, `42`) | **PARTIAL** — skips `-1`/`G`, **misses duplicate `topk_ids`, all-`-inf`/`NaN` logits, `masked_m==0` all-skip** | **PARTIAL** — rewrites `topk_ids` in place (`L524-532`) for `M=32` only; **doesn't mutate activations/weights/`M=1,8,512`**, no post-timing check | **FAIL** — misses `K=128`, `K=4096` (`>CB=2048`), fused-combine cancellation, all-`-inf` logits | **FAIL** — GEMM & fused-combine gates (`L380-381, 614`) are **COSINE-ONLY (`>0.9998`)** (computes `max_rel` at `L612` but **never gates on it**!) | **FAIL** — compares only against `0.3.0`; **zero FP64 reference** |
| `tests/test_attn_parity.py` | **FAIL** — fixed seeds (`1000+...`, `2000+...`, `3000+...`) | **FAIL** — never tests `V_pool`/`K_pool` tail NaN, `softmax_scale=0.0`, `q_len > kv_len`, `page_size=96` | **PARTIAL** — tests eager->capture->replay->eager, **never mutates `Q/K/V/block_table/seq_lens/kv_indices` in place**! | **FAIL** — only `randn * 0.5`; **misses extreme logits `±80`, saturated softmax, `m*scale >= 2^27`** | **FAIL** — **COSINE-ONLY (`>0.98`/`0.985`/`0.995`)** (`L209,256,607-609`)! Literally passed `v2`'s **99.32% magnitude collapse** (`cos=0.999618`)! | **FAIL** — BF16 `F.scaled_dot_product_attention` + `0.3.0`; **zero FP64 reference** (missed `0.3.0`'s own `q_lo//16` bug!) |
| `tests/test_cross_device_2gpu.py` | **FAIL** — unseeded default `randn` (single small shapes) | **PASS** for device isolation (`cuda:1` while active=`cuda:0`) | **FAIL** — replays on unchanged inputs; no in-place mutation | **FAIL** — small Gaussian tensors only | **PASS** (`torch.equal` eager==graph) | **FAIL** — self-consistency only |
| `tests/run_e2e_5090.sh` | **FAIL** — runs only fixed-seed parity + subset of frozen tests | **PARTIAL** — runs `test_misaligned_x`, `test_dense_v1` `a-f`, `test_public_surface`; **omits `test_mxfp8_compact_sm120.py`, `test_fp8_k128_sm120.py`, `test_fp8_quantization.py`** | **PARTIAL** — runs frozen `test_cuda_graph.py` | **FAIL** — no OOD/FP64 stress suite | **FAIL** — inherits all cosine-only gaps above | **FAIL** — no FP64 reference suite |
| `build/gates.py` | N/A (CPU/binary gates) | **PASS** (Gate 1 snapshot, Gate 2 public surface, Gate 4 schema, Gate 5 AST lint) | N/A | **PARTIAL** (Gate 6 checks `STACK=0, LOCAL=0, REG<=cap` via `cuobjdump`, but **does not check `cp.async.bulk` alignment or PTX/SASS hazards**) | **PASS** for binary gates | N/A |
| `contracts/0.3.0/tests/` | **FAIL** — fixed seeds (`M*1009+...`, `0xBEEF`, `42`) | **STRONG** on alignment (`test_misaligned_x`), compact sentinels (`test_mxfp8_compact_sm120`), dense refusals (`test_dense_v1`) | **PARTIAL** — `test_cuda_graph.py` rewrites `topk_ids` in slot route (`L252-264`), **misses in-place mutation for dense/quant/attention** | **PARTIAL** — `test_fp8_quantization` tests zeros/subnormals; **no attention OOD/extreme logits, no MoE cancellation, no `quantize_1x128` allocator poison** | **MIXED** — `test_dense_v1` & `test_mxfp8_compact` use bit-exact/elementwise bounds; `test_mxfp8_correctness`, `test_fp8_k128`, `test_mxfp8_paged_prefill` use **cosine-only (`0.985`/`0.999`)** | **PARTIAL** — `test_dense_v1` uses FP64 exact-int; attention & MoE use BF16/FP32 refs |

### 4.2 Concrete Verifier Tightening Patch Proposals (Tighten-Only — NOT Applied)

> **Policy**: Per audit rules, NO files under `tests/`, `build/`, or `contracts/` were modified. All patches below are proposals ready for user confirmation.

#### Patch 1: Eliminate Cosine-Only Loopholes Across `tests/test_{dense,moe,attn}_parity.py` (Defense #5 + #6)
Add a shared strict FP64 metric gate `assert_strict_fp64(cand, ref64, *, max_rel_l2, max_abs_rel, min_cos)` checking **ALL FOUR** simultaneously: `torch.isfinite(cand).all()`, `rel_l2 <= max_rel_l2`, `max_abs / (ref64.abs().max() + 1e-12) <= max_abs_rel`, and `cos >= min_cos`:
```diff
--- a/tests/test_attn_parity.py
+++ b/tests/test_attn_parity.py
@@ -205,11 +205,15 @@
         ref = _ref_sdpa_prefill(q, k, v, scale, causal)
+        ref64 = _ref_sdpa_prefill_fp64(q, k, v, scale, causal)
         cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
+        diff = out.double() - ref64
+        rel_l2 = float(diff.norm() / (ref64.norm() + 1e-30))
+        max_rel = float(diff.abs().max() / (ref64.abs().max() + 1e-12))
         key = f"prefill_d{D}_b{B}_sq{Sq}_sk{Sk}_hq{H_q}_hkv{H_kv}_c{int(causal)}"
-        assert not torch.isnan(out).any(), f"{key}: NaN in output"
-        assert cos > 0.98, f"{key}: cos={cos:.6f} < 0.98"
+        assert torch.isfinite(out).all(), f"{key}: non-finite output"
+        assert cos >= 0.995 and rel_l2 <= 0.08 and max_rel <= 0.15, (
+            f"{key}: cos={cos:.6f} rel_l2={rel_l2:.4e} max_rel={max_rel:.4e}"
+        )
@@ -605,9 +609,12 @@
-            thresh = 0.995 if k.endswith("_n5") else 0.999
-            if c < thresh:
-                failures.append(f"{k}: cos vs 0.3.0 = {c:.6f} < {thresh} (max_diff={max_d:.4e})")
+            # For ragged unaligned _n5, compare BOTH v2 and 0.3.0 against pure FP64 dequantized SDPA
+            # instead of loosening parity threshold to 0.995!
+            rel_l2_030 = float((a.double() - b.double()).norm() / (b.double().norm() + 1e-30))
+            if not k.endswith("_n5") and (c < 0.9995 or rel_l2_030 > 0.02):
+                failures.append(f"{k}: cos={c:.6f} rel_l2={rel_l2_030:.4e} max_diff={max_d:.4e}")
```
And similarly in `tests/test_dense_parity.py:96-97, 209-210, 242-243, 455-457` (add `rel_l2 <= 0.06` vs FP64 `x.double() @ w.double().t()` and `rel_l2 <= 0.015` vs `0.3.0`) and `tests/test_moe_parity.py:380-381, 611-616` (gate on `rel <= 0.05` and `rel_l2 <= 0.02` in addition to `cos >= 0.9998`, plus FP64 MoE reference!).

#### Patch 2: Add Mandatory Post-Timing In-Place OOD Mutation + Graph Replay Re-Check (Defense #3)
In `tests/test_{quant,dense,moe,attn}_parity.py`, upgrade every CUDA Graph test and benchmark harness to:
1. Replay 30×, verify bit-exact match vs eager.
2. **Mutate ALL captured input buffers in place (`copy_`)** with fresh OOD tensors (opposite sign, rescaled weights/scales, permuted `block_table`/`paged_kv_indices`, changed `seq_lens` including `0`, new `topk_ids` with `-1`/`>=G` skips).
3. Replay the SAME graph, assert output **changed** from pre-mutation snapshot AND is **bit-exact** with a fresh eager call on the mutated inputs.
4. For `DecodePagedPlan`, explicitly test `eager -> capture -> replay -> eager -> mutate -> replay` interleaving.
5. Add a 1,000-call varying-shape + eager/graph interleaving leak check asserting `abs(delta_alloc) < 1 MiB` and `driver_delta_free < 50 MiB` (directly blocks KDA Real Bug #3 before `perf/r2-tma-sm120` can merge!).

#### Patch 3: Add Dynamic Seeds + Adversarial OOD Stress Suite to `tests/run_e2e_5090.sh` (Defenses #1, #2, #4, #6)
Promote our audit probes (`probe_attn_fp64.py`, `probe_quant_epilogue_fp64.py`, `probe_moe_fp64.py`, `probe_graph_replay_leak.py`, `probe_followup_discrepancies.py`) into a permanent `tests/test_adversarial_fp64.py` gate invoked by `tests/run_e2e_5090.sh` (alongside currently omitted frozen tests `test_mxfp8_compact_sm120.py`, `test_fp8_k128_sm120.py`, and `test_fp8_quantization.py`), adding:
- Fresh random seed (`int.from_bytes(os.urandom(4), "little")` printed for replayability) + hidden holdout shapes `(M=17, 65, 193, N=384, K=640, 4096)`.
- Attention OOD: `m * scale_log2 in [2^20 .. 2^28]`, `softmax_scale = 0.0`, `seq_lens = [0, 1, 31, 32, 33]`, `page_size = 96`, `q_len > kv_len`, unaligned `q_lo = 8` with 10⁵ scale jump, and `V_pool`/`K_pool` tail-slot `0x7F` / `+448.0` tests.
- Quant/Dense OOD: allocator-poisoned `quantize_1x128(M=5, K=256)` + `repack_fp8_act_scales`, `linear_fp8` non-UE8M0 check, `gelu_erf` & `silu` negative tails `[-12..-2]`, `0.0`, `-0.0`, `±inf`, `NaN`, `bf16` max, exact `448*2^k` boundaries.
- MoE OOD: all `masked_m == 0`, `K=128` & `K=4096`, `moe_topk_from_logits` on all-`-inf`/`+inf`/`NaN`, compact `m8` boundary checks, and fused-combine cancellation bounds.

---

## 5. Performance Impact Summary for Fixing All `confirmed` Items

| Confirmed Item | Fix Summary | Estimated RTX 5090 Perf Impact |
|---|---|---|
| **#1 Attention exponent-folding (`attn_prefill`, `attn_paged_prefill`, `attn_decode_paged`)** | Compute `fma(s - new_max, scale_log2, 8.0)` and zero-mask `s == -inf` instead of `fma(s, scale_log2, 8.0 - new_max * scale_log2)` | **~0% on decode & D=128/256 prefill; <= 1–2% on D=32 prefill** (1 `sub.rn.f32x2` hidden behind MUFU `ex2.approx` & tensor-core MMA) |
| **#2 `moe_topk_from_logits` all-`-inf`/`NaN` clamp (`moe_glue.py:303-306`)** | Guard `if be < E: s_v[w_off + be] = neg_inf` without overwriting `be = 0` | **0.0%** (same instruction count) |
| **#3 MoE compact `m8` row cap (`moe_grouped.py:1625-1628`)** | Loop over 8-row chunks up to `min(masked_m[g], act_rows)` in compact mode (or enforce distinct-`topk_ids`) | **0.0%** on legal `masked_m[g] <= 8` (loop runs once) |
| **#4 `quantize_1x128` pad-row zeroing (`_quant_ops.py:259`)** | Set `zero_pad_rows = 1` unconditionally | **~0.0%** (<= 3 extra 4-byte writes per K-block) |
| **#5 `linear_fp8` / `linear_qx` unchecked FP32 scales (`_dense_ops.py:962-963,1020`)** | Document precondition or run async device-side validation/trap in eager mode (preserve sync-free capture for `test_cuda_graph.py`) | **~0.0%** (repack kernel already reads every scale word) |
| **#6 Paged attention KV tail `0x7F` NaN masking** | Document finite-tail precondition (0%) OR zero-mask partial tail tile (`seq_len % 32 != 0`) during `s_V` load | **0.0%** (doc) or **< 0.5%** (mask last tile only) |


---
---

# Round-3 Adversarial Audit: Compute Kernels + Issue #6 SM120 P2P Comm + Benchmark Integrity

- **Audit Date**: 2026-12-03
- **Audited Commit**: `e381fe1` (branch `audit/kda-hack-audit-r3`, worktree `/Users/aniya/agy_fso/fso_v2_wt_audit_r3`, 69 AOT `sm_120a` cubins)
- **Hardware**: Dual NVIDIA GeForce RTX 5090 (`sm_120a`, 170 SMs, 96 MiB L2, PCIe Gen 5 x16 BAR1 P2P on GPUs 2 & 3; GPU 0 untouched), CUDA 13.0, PyTorch 2.x (`fso 0.4.0`)
- **Auditor Scope**: Fresh, independent adversarial audit. Zero modifications to `kernels/`, `python/`, `build/`, `tuned/`, `tests/`, `bench/`, or `contracts/`. All dynamic probes saved under `runs/audit/probe_r3_*.py`.
- **Reference Baseline**: NVlabs/kda (`hacking_example/README.md`, `README.md`, `bench.py`, `origin/pages:app/blog/2026-09-27-kda-for-kda/page.tsx`) inspected read-only via `git -C ~/refs/kda show`.

---

## R3-0. Executive Summary (Brutally Honest Verdict)

**No intentional benchmark-gaming hacks** (no distribution constants, shape/seed hardcoding, state truncation, or output-caching shortcuts) were found in any Round-3 compute kernel or Issue #6 P2P collective. **However, adversarial static + PTX/SASS + RTX 5090 hardware probing uncovered 5 BRAND-NEW `confirmed` bugs (including 2 silent data-corruption race conditions under default settings and 2 GPU illegal/misaligned memory-access crashes), confirmed 4 carry-over Round-2 bugs remain unfixed, and identified 7 `suspect` numerical/benchmark-methodology flaws.**

### R3 Status of Prior Round-2 Findings
| Prior Round-2 Item | Round-3 Status (`e381fe1`) |
|---|---|
| R2 Confirmed #1: Attention exponent-folded softmax cancellation & `scale=0` NaN | **STILL UNFIXED** — now also affects new `D=256` Split-D, collapses on natural `1e4` UE8M0 scales at normal `1/sqrt(D)`, AND silently drops partial tail splits in `sp=4, scale=0`! |
| R2 Confirmed #2: `moe_topk_from_logits` OOB on `s_v` (`all -inf`/`NaN`) | **PARTIALLY FIXED -> NEW CRASH INTRODUCED**: `s_v` guard at `moe_glue.py:409` prevents crash without `expert_map`, **but `moe_glue.py:430-431` indexes `expert_map[0x7FFFFFFF]` -> guaranteed GPU illegal memory access crash with `expert_map` (EP=2)!** |
| R2 Confirmed #3: MoE compact `m8` row cap (`M=4, dup_hot0`) | **FIXED** (`m8` removed; unified WS 3D TMA Decode/Mid-32 uses `max_rows = act_rows`; verified `cos=0.99806` on `M=4, dup_hot0`) |
| R2 Confirmed #4 (`quantize_1x128` pad-row zeroing) | **FIXED** (`_quant_ops.py:258` sets `zero_pad_rows = 1`) |
| R2 Confirmed #5 (`linear_fp8` / `linear_qx` `check=False` silent scale truncation) | **STILL UNFIXED** (`_dense_ops.py:1109-1110, 1167`; confirmed 67.35% silent error on `1.75*1.75`) |
| R2 Confirmed #5b (`linear_mxfp8_raw` missing `sx`/`sw` validation) | **STILL UNFIXED** (`_dense_ops.py:854-910`; also confirmed in `linear_mxfp8_grouped_masked` accepting transposed `sw`) |
| R2 Suspect: `moe_build_routing_multi_sm120_kernel` missing Phase-4 GPU fence | **FIXED** (`moe_glue.py:895` adds `cute.arch.fence_acq_rel_gpu()`) |

### R3 Summary of All `confirmed` and `suspect` Findings

| ID | Group | Verdict | File & Line | Summary & Hardware Proof |
|---|---|---|---|---|
| **R3-C1** | Grp 4 (P2P Comm) | **`confirmed`** | `kernels/sm120/comm_p2p.py:994, 1016, 1096, 1323, 1336, 1438`; `python/fish_scales_ops/comm/__init__.py:409-413` | **CRITICAL SILENT DATA-CORRUPTION RACE**: Varying `H <= comm.hidden` on one `P2PComm` computes `slot_bytes = stage_rows * H * 2` dynamically, causing `ep=1, H=2048` and `ep=2, H=1024` to collide at exact byte offset `2 MiB`. On GPUs 2 & 3 with **zero artificial skew**, **8/400 cycles (3,264 elements) silently corrupted** (`-199.0`/`-98.0` instead of `+3.0`). |
| **R3-C2** | Grp 3 (Dense TP=2) | **`confirmed`** | `kernels/sm120/dense_smallm.py:1683, 1844, 2005, 2166, 2327, 2488, 2656, 2737, 2907, 2988`; `kernels/sm120/quant.py:300, 405, 518, 644, 763` | **CRITICAL SILENT DATA-CORRUPTION RACE (DEFAULT `FSO_DISABLE_PDL=0`)**: All 8 `dense_smallm` kernels issue `_rt1_preload8`/`_rt2_preload4` global reads of `W_u8`/`SW_i32` **BEFORE `pdl_prologue` (`griddepcontrol.wait`)**. Chaining `quantize_1x32_packed(w) -> linear_mxfp8_bf16x(x, w_q, sw)` corrupted **199/200** iters (`M=8, N=128, K=2048`, `err=256.0`, returned `0.0` vs `±256.0`), **16/200** even at `M=1, N=2048, K=2048`, vs **0/2,000** with `FSO_DISABLE_PDL=1`! |
| **R3-C3** | Grp 2 (MoE EP=2) | **`confirmed`** | `kernels/sm120/moe_glue.py:408-410, 429-431` | **CRITICAL GPU CRASH (EP=2)**: `moe_topk_from_logits` with `expert_map` executes unguarded `eid = expert_map[eid]` when `eid == 0x7FFFFFFF` (all-`-inf`, all-`NaN`, or `< topk` finite logits), reading ~8 GiB OOB -> **100% CUDA illegal memory access crash (`rc=1`)** across all 3 triggers on RTX 5090. |
| **R3-C4** | Grp 1 (Attn Decode) | **`confirmed`** | `kernels/sm120/attn_decode_paged.py:821-822`; `python/fish_scales_ops/_ops/_attn_ops.py:345-415` | **GPU CRASH**: `mxfp8_decode_paged` uses `ldg32_nc` on `uint8` `q_scales` / `k_chan_scale` with zero 4-byte alignment check. Passing `q_scales.data_ptr() % 4 == 1` crashed on RTX 5090 (`rc=1`, `cudaErrorMisalignedAddress`). |
| **R3-C5** | Grp 1 (Attn Decode) | **`confirmed`** | `python/fish_scales_ops/_ops/_attn_ops.py:394-396` | **SILENT OUTPUT DROP**: Raw-op `mxfp8_decode_paged(..., has_sync=0)` with `o_partial.data_ptr() % 16 == 4` clones `op_f32` and discards the writes: `m_partial_updated=True`, **`o_partial_COMPLETELY_UNTOUCHED=True`**. |
| **R3-C6** | Grp 1 (Attn Decode) | **`confirmed`** | `kernels/sm120/attn_decode_paged.py:1054-1059, 1072-1104, 1403` | **CARRY-OVER R2 BUG #1 (STILL UNFIXED, NOW ALSO D=256)**: `scale=0, sp=1` -> 100% NaN (`D=128` & `D=256`); `scale=0, sp=4` -> **silently drops partial tail split via `lk > 0.0` (`rel_l2=0.116`)**; natural `1e4` BF16 `Q/K` at normal `scale=1/sqrt(D)` -> **`cos=0.676, rel_l2=0.740` (D=128) / `cos=0.739, rel_l2=0.674` (D=256)**. |
| **R3-C7** | Grp 3 (Dense TP=2) | **`confirmed`** | `python/fish_scales_ops/_ops/_dense_ops.py:1109-1110, 1167` | **CARRY-OVER R2 BUG #4 (STILL UNFIXED)**: `linear_fp8` / `linear_qx` pass `check=False` to scale repack; non-pow2 scales `1.75*1.75` silently produce `256.0` instead of `784.0` (**67.35% silent error**). |
| **R3-C8** | Grp 2 & 3 (Raw Ops) | **`confirmed`** | `python/fish_scales_ops/_ops/_dense_ops.py:854-910`; `_moe_ops.py` | **CARRY-OVER R2 BUG #5 (STILL UNFIXED + GROUPED)**: `linear_mxfp8_raw` accepts 1-element `sx`/`sw` without error (`rc=0`); `linear_mxfp8_grouped_masked` silently accepts transposed `sw` `(G, N, K//128)` instead of `(G, K//128, N)`. |
| **R3-C9** | Grp 5 (P2P Bench) | **`confirmed`** | `bench/bench_p2p_comm_5090.py:287-335` | **BENCHMARK METHODOLOGY BUG**: Table 4 `fi_rmsnorm(out_p2p_tmp, res_tmp, ...)` mutates `res_tmp` **in-place** across 4,000 graph replays (20×200), overflowing `res_tmp` to `±Inf`/`NaN` during timing (vs out-of-place fused `fso.comm`), with zero RMSNorm correctness verification. |
| **R3-S1** | Grp 4 (P2P Comm) | **`suspect`** | `kernels/sm120/comm_p2p.py:674-715` vs `:748-816` | **RMSNorm Fast/Slow 1-ULP Discontinuity + FP32 Overflow**: Identical rows `0..127` differ on **18.45% of elements (48,378/262,144)** by 1 BF16 ULP across `M=128 -> M=129` (fast normalizes FP32 `r`; multipass rounds `res_out` to BF16 before Pass 2). Also `|x| >= 1e18` overflows FP32 `r*r` -> `inv_rms=0` -> **100% zero collapse** vs finite FP64. |
| **R3-S2** | Grp 4 (P2P Comm) | **`suspect`** | `python/fish_scales_ops/_ops/_comm_ops.py:266-294` | **Auto-Sizing Bug**: `prepare(hidden=65536, stage_rows=None)` rounds `max_cap_rows=127` UP to `128`, exceeding the 64 MiB cap (`64.02 MiB`) and raising `ValueError` even with default `stage_rows=None`. |
| **R3-S3** | Grp 3 (Dense TP=2) | **`suspect`** | `kernels/sm120/dense_smallm.py`; `kernels/sm120/quant.py:1314` | **Small-Magnitude Floor**: `amax = fmax(amax, 1e-10)` wipes out normal small BF16 activations (`tiny_1e-20` -> `cos=0.0, rel_l2=inf`, 100% zero output), whereas UE8M0 scales reach `2^-127 (~5.9e-39)`. |
| **R3-S4** | Grp 5 (Compute Bench) | **`suspect`** | `bench/bench_qwen35_35a3_5090_tp2.py:53` | **MFU% vs Actual Boost Clock**: Uses `PEAK_FP8_TFLOPS = 838.0` (2407 MHz spec) while live `nvidia-smi` under MXFP8 GEMM load measured **2797–2932 MHz** (`~975–1021 TF`, **+16–22%**), inflating reported MFU% relative to actual SM clock; `sm_mhz` logged only in MoE 1A, omitted in Dense Suite 2 and Attn Suite 3. |
| **R3-S5** | Grp 5 (Compute Bench) | **`suspect`** | `bench/bench_qwen35_35a3_5090_tp2.py:323, 365, 390, 418, 518` | **Cold-L2 Rotation Gaps (`< 192 MiB`)**: Attn Prefill 3A (`max_r=32`) rotates only `8.4–66 MiB` for `S=512..4096` (**< 96 MiB L2 = WARM L2!**) and `132 MiB` at `S=8192` (`Q` unrotated); MoE `max_r=16` drops `< 192 MiB` when `active <= 3`; Decode 3C `B=1, KV=1024` is `128 MiB`; Dense activations `x` unrotated (`16 MiB` warm at `M=4096`). |
| **R3-S6** | Grp 5 (P2P Bench) | **`suspect`** | `bench/bench_p2p_comm_5090.py:349-353` | **Metric Framing & NCCL Sensitivity**: `vsNCCL = dNCCL / max(dFused, 1e-6)` reports **delta-cost ratio**, NOT end-to-end `(+NCCL)/Fused` speedup (explodes toward `∞` when overlap drives `dFused <= 0`); doesn't sweep `NCCL_CUMEM_ENABLE=0 vs 1`; only checks `out_fused == out_p2p_sep` (never vs `out_nccl` or FP64). |
| **R3-S7** | Grp 5 (Verifiers) | **`suspect`** | `bench/bench_qwen35_35a3_5090_tp2.py`; `tests/test_comm_p2p_5090.py` | **Missing KDA Defenses (D1, D2, D4, D6)**: Compute bench has zero assertions and skips correctness on MoE `M>256`/1B/1C/1D; `test_comm_p2p_5090.py` uses fixed seeds, fixed `H=2048/4096` (missed R3-C1!), FP32-only ref (no FP64), and lacks odd-M RS/bad-H refusal, `out=x`, `SYNC_MODE=0`, all-`-1`, dup-slot, and extreme-RMSNorm tests. |

---

## R3-1. Group-by-Group Adversarial Kernel Audit (Checklist A–H)

### Group 1: Attention Decode (`kernels/sm120/attn_decode_paged.py`, `_ops/_attn_ops.py`, `attention/backends/sm120_mxfp8_decode.py`)

| Check | Status | Evidence & Citations |
|---|---|---|
| **A. Distribution constants** | `clean` | Zero hardcoded distribution/variance constants; pure `softmax_scale * log2(e)`. |
| **B. Shape/layout hardcoding** | `confirmed` (R3-C4, R3-C5) | `D=32/64/128/256`, `page_size=32/64`, odd GQA `1,3,5,7,17,33`, non-pow2 `kv_split_k=3,5,7,33,48,64`, and `seq_len=0,1,31,32,33,63,65,129,513` all passed `16/16` vs pure FP64 (`cos >= 0.9998`). **Confirmed bugs**: (1) `attn_decode_paged.py:821-822` uses `ldg32_nc` on `uint8` `q_scales`/`k_chan_scale` without 4B alignment validation -> `rc=1` misaligned crash at `ptr%4=1`; (2) `_attn_ops.py:394-396` silently clones and discards non-16B-aligned `o_partial` when `has_sync==0`. |
| **C. State/history truncation** | `clean` | Full paged KV scan verified across shuffled physical page pools and `seq_len=0..513`; `D=256` 2-warp Split-D `s_K[cur]` aliasing (`L992-1017`, `stages=3`) has `cute.arch.barrier()` at L998 separating prior-iter reads of `pf` from `cp.async` into `pf` at L1003. |
| **D. Extreme numerical values** | `confirmed` (R3-C6) | **Round-2 Bug #1 still unfixed & now in `D=256` Split-D** (`attn_decode_paged.py:1054-1059, 1072-1104, 1403`): `scale=0, sp=1` -> 100% NaN (`D=128` & `D=256`); `scale=0, sp=4` -> masked tail positions yield `fma(-inf, 0.0, 8.0) = NaN` and `if lk > 0.0` at L1403 silently drops the tail split (`rel_l2=0.109` / `0.116`); natural finite `1e4` BF16 `Q/K` at **normal `scale=1/sqrt(D)`** collapses to `cos=0.676, rel_l2=0.740` (`D=128`) and `cos=0.739, rel_l2=0.674` (`D=256`). |
| **E. Low-precision intermediates** | `clean` | Accumulators `O_partial`/`M_partial`/`L_partial` are FP32; online softmax rescales in FP32; `D=256` high-dynamic-range `cos >= 0.999985`. |
| **F. Caching, Replay & Memory Ordering** | `clean` | **SM120 SASS verified sound** (`cuobjdump --dump-sass /home/aniya/fso_v2/cutlass_mxfp8_decode_paged_d256_sm120*.cubin`): emits `STG.E.NA.64` -> `BAR.SYNC.DEFER_BLOCKING 0x0` -> T0 `MEMBAR.ALL.GPU; ERRBAR; CGAERRBAR; ATOMG.E.ADD.STRONG.GPU; CCTL.IVALL` -> `@!P1 STG.E.NA [sync], RZ` -> `BAR.SYNC.DEFER_BLOCKING 0x0` -> `LDG.E.NA.128`. By PTX 8.5 cumulativity (`BAR.SYNC` + T0 `atom.acq_rel.gpu` = `MEMBAR.ALL.GPU` release + SM-wide `CCTL.IVALL` L1 invalidation), all prior CTA `STG.E.NA.64` writes are visible in L2 to the winning CTA's weak `LDG.E.NA.128`. Dynamically confirmed: 50/50 bitwise-identical runs (`sp=7, 32, 48`), `sync_nonzero=0`; **1,000× CUDA Graph replay** + alternating `seq_len=0/1/33/65/512` + OOD mutation + eager/graph interleaving on same `DecodePagedPlan` had **`bad=0`**, `sync_nonzero=0`, `torch_alloc_delta_MB=+0.00` (`sp=32`). |
| **G. Missing/unverified outputs** | `confirmed` (R3-C5) | Unaligned `o_partial` silent drop when `has_sync==0`. |
| **H. Suspicious comments** | `clean` | Zero threshold-gaming or shortcut comments found. |

**Probe 1 Output (`runs/audit/probe_r3_attn_decode.py`, RTX 5090 GPU 2)**:
```text
[1] Pure FP64 Reference Sweep: 16/16 passed (D=32/64/128/256, odd GQA 1..33, splits 1..64, seq_lens 0..513, cos>=0.999806)
[2] D=256 split={7,32,48}: 50 runs bitwise_mismatches=0 sync_nonzero=0 vs_fp64 cos=0.999996 rel_l2=0.00295..0.00299
[3] D=128 sp=1 scale=0.0: finite=False nan_frac=1.0000 | D=128 sp=4 scale=0.0: finite=True cos=0.994110 rel_l2=0.10907
    D=256 sp=1 scale=0.0: finite=False nan_frac=1.0000 | D=256 sp=4 scale=0.0: finite=True cos=0.993225 rel_l2=0.11641
    D=128 sp=1,4 natural_huge_UE8M0 (scale=1/sqrt(D)): cos=0.676076 rel_l2=0.73950
    D=256 sp=1,4 natural_huge_UE8M0 (scale=1/sqrt(D)): cos=0.739336 rel_l2=0.67393
[4] 1000x Graph replay + OOD mutation + eager interleave (sp=7,32): bad=0, sync_nonzero=0, torch_alloc_delta_MB=+0.00 (sp=32)
[5] Unaligned o_partial (ptr%16=4, has_sync=0): m_partial_updated=True, o_partial_COMPLETELY_UNTOUCHED(SILENT_DROP)=True
    Unaligned q_scales (ptr%4=1, D=128): rc=1 (CUDA kernel misaligned address error)
```

---

### Group 2: MoE EP=2 (`kernels/sm120/moe_grouped.py`, `kernels/sm120/moe_glue.py`, `kernels/sm120/quant.py`, `_ops/_moe_ops.py`)

| Check | Status | Evidence & Citations |
|---|---|---|
| **A. Distribution constants** | `clean` | Zero distribution constants. |
| **B. Shape/layout hardcoding** | `confirmed` (R3-C8) | **8-CTA Cluster DSMEM Routing (`moe_glue.py:1883-2120`) + `cta256` + `multi`** passed **20/20** exact CPU checks across `P={0, 1, 128, 129, 1024, 1025, 8192, 8193, 65536}`, `G={1, 2, 128, 256, 257, 512}`, all-`-1`, single hot expert (`65,536` pairs to Expert `0` and Expert `255`), and duplicate/unsorted IDs. **WS 3D TMA Decode (`BM=16, BN=64`), Mid-32 (`BM=32, BN=128`), Prefill (`BM=128, BN=128`)** passed **21/21** vs pure FP64 (`cos >= 0.9977`, `M=4, dup_hot0` Round-2 Bug #3 confirmed FIXED, odd `H=384/640`, `I=128/256`). **Confirmed gap**: `linear_mxfp8_grouped_masked` silently accepts transposed `sw` `(G, N, K//128)` instead of `(G, K//128, N)` without shape validation. |
| **C. State/history truncation** | `clean` | Continuous cross-tile `(stage, parity)` ring in `moe_grouped.py` is lockstep across expert/tile transitions; `STG.128/64` shfl.bfly epilogue predicates `r_in < rows_valid` cleanly (`M=1,3,15,16,17,31,32,33,131` all pass). |
| **D. Extreme numerical values** | `confirmed` (R3-C3) | **`moe_glue.py:429-431` GPU CRASH**: `moe_topk_from_logits` with `expert_map` executes `eid = expert_map[eid]` without checking `eid < E`. Whenever a row has all-`-inf`, all-`NaN`, or `< topk` finite logits, `eid == 0x7FFFFFFF` reads ~8 GiB OOB -> **CUDA illegal memory access (`rc=1`)**! |
| **E. Low-precision intermediates** | `clean` | SwiGLU & combine accumulate in FP32; OOD `100x` scale and channel-varying `2^[-6..6]` inputs pass (`cos >= 0.9979`). |
| **F. Caching & replay** | `clean` | CUDA Graph in-place routing mutation (`sparse_uniform -> ALL_HOT_EXPERT_0 -> ALL_NEG1_EP2 -> ALL_HOT_LAST_127 -> OOD_100x_mixed`): **`0/5` failures** (`max_abs=0.0` on `ALL_NEG1_EP2`, `cos >= 0.9978` on active cases). 1,000-call varying-`M` TMA descriptor leak test: **`driver_free_delta_MB=+0.00`, `torch_alloc_delta_MB=+0.00`**. |
| **G. Missing/unverified outputs** | `clean` | **`quantize_1x32_grouped_gather` empty-token skip (`quant.py:1302-1324`)**: Verified `bucket=512, live=1` across `topk={1,8,32,33} x K={128,384,2048}` with `0x7F`/`0xFF` NaN-poisoned output buffers: live rows are bit-exact vs `quantize_1x32`, dead padded rows stay untouched (matching 0.3.0 sentinel contract), and **`grouped_gemm_poison_leak_bad=0/12`** — zero NaN/poison leaks into `linear_mxfp8_grouped_masked`! |
| **H. Suspicious comments** | `clean` | Zero suspicious comments. |

**Probe 2 Output (`runs/audit/probe_r3_moe.py`, RTX 5090 GPU 2)**:
```text
[1] moe_topk_from_logits + expert_map:
    all_neginf_NO_map: rc=0 (ids=2147483647, w=nan) | all_nan_NO_map: rc=0
    all_neginf_WITH_expert_map: rc=1 (CUDA illegal memory access)
    all_nan_WITH_expert_map: rc=1 (CUDA illegal memory access)
    partial_valid_lt_topk_WITH_map (2 valid, topk=8): rc=1 (CUDA illegal memory access)
[2] 8-CTA Cluster DSMEM + cta256 + multi routing: 20/20 passed (exact CPU match on masked_m, blk0, slot_of_flat, row_map, weight_of_slot, slot_to_expert, slot_sched, slot_tiles)
[3] WS 3D TMA Decode/Mid32/Prefill fso.moe.layer vs FP64: 21/21 passed (failures=0, M4_R2BUG3_dup_hot0 cos=0.998060, M64_all_neg1_ep2 max_abs=0.0)
[4] quantize_1x32_grouped_gather 0x7F/0xFF poison probe: 12/12 passed (live_exact=True, dead_untouched_poison=True, grouped_gemm_poison_leak_bad=0)
[5] CUDA Graph in-place routing mutation: 5/5 passed | 1000-call varying-M TMA leak: driver_free_delta_MB=+0.00, torch_alloc_delta_MB=+0.00
```

---

### Group 3: Dense TP=2 (`kernels/sm120/dense_smallm.py`, `kernels/sm120/dense_mxfp8.py`, `_ops/_dense_ops.py`)

| Check | Status | Evidence & Citations |
|---|---|---|
| **A. Distribution constants** | `clean` | Zero distribution constants. |
| **B. Shape/layout hardcoding** | `confirmed` (R3-C8) | `dense_smallm` passed **48/48** checks (`M={1,3,5,7,8,9,15,16,17,31,33,63}`, `K={512,768,2048,4096}`, `N={128,1024,2048,4608,6144}`, bf16x & prequant, identity & bias+res+gelu). All **5 WS 2D TMA + 1D bulk TMA scale tiles** (`32x64`, `64x64`, `128x64`, `128x128`, AND new **`160x128`** at `M=1441, 1537, 1600, 2049, 2177`) passed **50/50** (all 5 epilogue modes: BF16-staged identity, bias, residual, GELU, all-3). `dense_splitk_reduce` (`FSO_FORCE_KSPLIT=4`) passed **8/8** on odd `M={17,65,129,161}`, `N={128,384,2048,4608}`. **Confirmed carry-over bug**: `linear_mxfp8_raw` still skips `sx`/`sw` size validation (R3-C8). |
| **C. State/history truncation** | `clean` | `160x128` Half-0/Half-1 swizzle and `sa_rows = min(160, m_pad - m0)` (`m_pad % 4 == 0`, 16B aligned) verified exact on `M=1441, 1537, 1600, 2049, 2177` without OOB. |
| **D. Extreme numerical values** | `confirmed` (R3-C7) + `suspect` (R3-S3) | **R3-C7**: `linear_fp8` with non-pow2 scales `1.75*1.75` silently truncates mantissa (`256.0` vs `784.0`, **67.35% error**). **R3-S3**: `dense_smallm` `amax = fmax(amax, 1e-10)` collapses normal small BF16 (`tiny_1e-20`) to 100% zeros (`cos=0.0, rel_l2=inf`); `+-65504`, `0.0`, `-0.0`, and `2^[-10..10]` mixed dynamic range all pass (`cos >= 0.9993`). |
| **E. Low-precision intermediates** | `clean` | BF16-staged identity epilogue (`dense_mxfp8.py:559-592, 1113-1144, 1596-1626, 3055-3085, 3805-3829`) is strictly gated on `has_epi == 0` (`has_bias | has_res | act_code == 0`), falling back to full FP32 SMEM staging whenever any epilogue fusion is active. |
| **F. Caching, Replay & PDL Ordering** | **`confirmed` (R3-C2)** | **CRITICAL PRE-PDL WEIGHT-LOAD RAW HAZARD (`dense_smallm.py:1683, 1844, 2005, 2166, 2327, 2488, 2656, 2737, 2907, 2988`)**: All 8 `dense_smallm` kernels call `_rt1_preload8(W_u8, SW_i32, ...)` or `_rt2_preload4(...)` **BEFORE `pdl_prologue(pdl, tidx, 1)` (`griddepcontrol.wait`)** whenever `nb <= _CB` (`K <= 2048..5120`). Because `quant.py` releases dependents at START (`pdl_prologue(pdl, tidx, 1)`) and PDL is ON by default (`config.py:106`), chaining `quantize_1x32_packed(w) -> linear_mxfp8_bf16x(x, w_q, sw)` causes `dense_smallm` CTAs to read stale/unwritten `W_u8`/`SW_i32` concurrently with `quantize_1x32_packed`! Confirmed on RTX 5090: **up to 199/200 iterations corrupted** under default `FSO_DISABLE_PDL=0` (`0/2,000` with `FSO_DISABLE_PDL=1`). Separate graph OOD mutation (`8/8` pass) and 1,000-call TMA descriptor leak (`+0.00 MB`) are clean. |
| **G. Missing/unverified outputs** | `clean` | All output tiles written cleanly. |
| **H. Suspicious comments** | `clean` | Comment at `dense_smallm.py:1682` (`# Pre-PDL: issue all 8 weight steps of first tile group BEFORE waiting & BEFORE X staging!`) candidly describes the unsafe static-weight assumption that causes R3-C2. |

**Probe 3 Output (`runs/audit/probe_r3_dense.py`, RTX 5090 GPU 2)**:
```text
[1] dense_smallm 48 standard checks: failures=0 | large_65504 cos>=0.99962 | tiny_1e-20 cos=0.000000 rel_l2=inf (1e-10 amax floor)
[2] Pre-PDL Weight-Load RAW Hazard (quantize_1x32_packed -> linear_mxfp8_bf16x, K=2048):
    FSO_DISABLE_PDL=0 (DEFAULT):
      M= 1 N= 128: graph_bad=157/200 (worst_err= 48.0)   M= 4 N= 128: graph_bad=196/200 (worst_err=256.0, min=0.0!)
      M= 8 N= 128: graph_bad=199/200 (worst_err=256.0, min=0.0!)   M=16 N= 128: graph_bad=  1/200 (worst_err=240.0)
      M= 1 N= 512: graph_bad= 20/200 (worst_err= 64.0)   M= 1 N=1024: graph_bad= 38/200 (worst_err= 48.0)
      M= 1 N=2048: graph_bad= 16/200 (worst_err= 56.0)
    FSO_DISABLE_PDL=1 (ALL 10 SHAPES): graph_bad=0/200 (worst_err=0.0) on EVERY shape (0/2,000 total)!
[3] All 5 WS 2D TMA tiles (32x64, 64x64, 128x64, 128x128, 160x128 @ M=1441/1537/1600/2049/2177) x 5 epilogues: 50/50 passed
[4] dense_splitk_reduce (FSO_FORCE_KSPLIT=4): 8/8 passed
[5] R2 Bug #4 linear_fp8 (1.75*1.75): ACCEPTED SILENTLY! got=256.0 expected=784.0 rel_err=0.6735
    R2 Bug #5 linear_mxfp8_raw bad sx/sw: rc=0 NO_VALIDATION_EXECUTED
    Graph OOD mutation: 8/8 passed | 1000-call varying-(M,N) TMA leak: driver_free_delta_MB=+0.00, torch_alloc_delta_MB=+0.00
```

---

### Group 4: Issue #6 SM120 PCIe Gen 5 P2P Comm (`kernels/sm120/comm_p2p.py`, `_ops/_comm_ops.py`, `comm/__init__.py`)

#### Deep PTX 8.5 / SM120 SASS Memory-Ordering & Cache-Coherency Verification
We disassembled `/home/aniya/fso_v2/cutlass_p2p_allreduce_sm120*.cubin` via `cuobjdump --dump-sass`:
- **Producer (`SYNC_MODE=1`, default)**: emits `STG.E.EF.128` (`st.global.cs.v4.u32` streaming evict-first over PCIe BAR1) -> `BAR.SYNC.DEFER_BLOCKING` (CTA-scope barrier) -> T0 `@!P1 MEMBAR.ALL.SYS; ERRBAR; CGAERRBAR; STG.E.STRONG.SYS` (`st.release.sys.global.u32`).
- **Consumer**: T0 polls with `LDG.E.STRONG.SYS` (`ld.acquire.sys.global.u32`) followed by **`CCTL.IVALL`** (SM-wide L1 cache invalidation!) -> `BAR.SYNC.DEFER_BLOCKING` -> all consumer threads load the peer payload via **`LDG.E.128.STRONG.GPU`** (compiled from `ld.global.cg.v4.u32`, bypassing L1 and hitting L2 coherently!).
- **PTX 8.5 Cumulativity Proof**: Under PTX 8.5 Base Causality Order, `W_i (STG.E.EF.128) -po-> bar.sync(T_i) -sync(cta)-> bar.sync(T_0) -po-> st.release.sys(T_0) -sync(sys)-> ld.acquire.sys(P_0) -po-> bar.sync(P_0) -sync(cta)-> bar.sync(P_j) -po-> ld.global.cg(P_j)` is **transitively causally ordered across `sys` scope**, and `LDG.E.128.STRONG.GPU` + `CCTL.IVALL` eliminates stale L1 lines across 4-slot ring wraps.
- **Fixed-`H` 4-Slot Ring Wrap-Around**: Sound! Because `bar.sync 0` separates chunks, while Rank 1 Consumer reads `slot(k-1)`, Rank 0 Producer can advance at most to `cur_ep = k+2` (`((k+2) - (k-1)) = 3 < 4`, distinct slots). Confirmed dynamically across `512` calls (`128` ring wraps) + asymmetric rank skew on BOTH `SYNC_MODE=1` and `SYNC_MODE=0`: **`0` bit mismatches, 100% cross-rank bit identity!**

#### Group 4 Checklist A–H Verdict
| Check | Status | Evidence & Citations |
|---|---|---|
| **A. Distribution constants** | `clean` | Zero distribution constants. |
| **B. Shape/layout hardcoding** | **`confirmed` (R3-C1)** + `suspect` (R3-S2) | **R3-C1 (CRITICAL SILENT CORRUPTION RACE)**: `comm/__init__.py:409-413` explicitly permits `H <= comm.hidden`, yet `comm_p2p.py:994` & `:1323` compute `slot_bytes = stage_rows * (H * 2)` dynamically instead of fixed `layout.slot_bytes`. Thus Call 1 (`H=2048, ep=5, slot=1`) writes `[2 MiB, 4 MiB)` and Call 2 (`H=1024, ep=6, slot=2`) writes `[2 MiB, 3 MiB)` — **100% byte collision**! Confirmed on GPUs 2 & 3 with zero artificial skew: **8/400 cycles (3,264 elements) silently corrupted** (`-199.0`/`-98.0` instead of `+3.0`). **R3-S2**: `prepare(hidden=65536, stage_rows=None)` fails with `ValueError (64.02 MiB > 64 MiB)` because `max_cap_rows=127` rounds up to `128`. Fixed-`H` edge cases clean: `M=0`, `M=1`, odd-`M` RS refusal, `H=12` refusal, `H={8, 24, 2056, 3072}` (`0/12` fails), `out=x` aliasing (`0/5` fails). |
| **C. State/history truncation** | `clean` | Fixed-`H` 4-slot ring wrap-around is sound (`0` bit mismatches over 128 wraps). |
| **D. Extreme numerical values** | `suspect` (R3-S1) | `moe_combine_reduce` passed all-`-1`, duplicate slots, and extreme `topk_w` (`1e-4, 50.0`) vs FP64 (`rel_l2 <= 0.00245`). **R3-S1**: RMSNorm at `|x| = 1e18` (`|r| = 3e18`) and `1e20` overflows FP32 `r*r` -> `inv_rms = 0.0` -> **100% zero collapse** (`zero_frac=1.0000`, `rel_l2=1.0000`) vs finite FP64 RMSNorm. |
| **E. Low-precision intermediates** | `suspect` (R3-S1) | **R3-S1**: RMSNorm `fast_path` (`M <= 128, H <= 2048`, `comm_p2p.py:674-715`) normalizes unrounded FP32 `r`, while `multipass` (`M > 128 or H > 2048`, `:748-816`) writes BF16 `res_out` and re-reads BF16 in Pass 2 -> **18.45% of identical rows `0..127` (48,378/262,144 elements) differ by 1 BF16 ULP** between `M=128` and `M=129` (`rel_l2` vs FP64 `0.001659` vs `0.002440`). |
| **F. Caching, Replay & Leaks** | `clean` | Fixed-`H` `SYNC_MODE=1` and `SYNC_MODE=0` both `0` mismatches; 10× `prepare/connect/close` lifecycle delta = **`+0.00 MB` on both ranks**; mixed AR/RS/AR+RMSNorm CUDA Graph 5× OOD in-place mutations = **`0` errors**. |
| **G. Missing/unverified outputs** | `clean` | All outputs verified bit-exact (AR/RS) or within BF16 rounding (combine/RMSNorm). |
| **H. Suspicious comments** | `clean` | Zero suspicious comments. |

**Probe 4 & 4b Outputs (`runs/audit/probe_r3_comm_p2p.py` + `probe_r3_comm_varyh_repro.py`, RTX 5090 GPUs 2 & 3)**:
```text
=== Varying-H Ring-Slot Collision Hardware Repro (GPUs 2,3) ===
  A_zero_skew_identical    (400 cycles): rank0_corrupt=  2 (elems=768), rank1_corrupt=  6 (elems=2496),
      samples=[(0, 36, 2, 192, [-199.0]), (0, 74, 1, 576, [-199.0]), (1, 10, 1, 192, [-98.0]), (1, 50, 1, 704, [-98.0])]
  B_side_stream_overlap    (400 cycles): rank0_corrupt=  2 (elems=640), rank1_corrupt=  0 (elems=0),
      samples=[(0, 56, 3, 576, [-199.0]), (0, 93, 2, 64, [-199.0])]

=== Probe 4 Core P2P Suite ===
  SYNC_MODE=1 fast_M64 / multichunk_M1024 (512 calls, 128 wraps + skew): 0 mismatches, cross_rank_crc_match=True
  SYNC_MODE=0 fast_M64 / multichunk_M1024 (512 calls, 128 wraps + skew): 0 mismatches, cross_rank_crc_match=True
  M=0 shapes_ok=True | odd_M_RS_rejected=True | H=12_rejected=True | out=x aliasing (5 modes): fails=[]
  workspace_bytes(H=65536, stage_rows=None) -> ValueError: requested workspace (64.02 MiB) exceeds 64 MiB cap (stage_rows=128)
  RMSNorm M=128 vs M=129 on identical rows 0..127: diff_elems=48378/262144 (18.45%), max_bf16_ulp=1
  RMSNorm extreme near_ovf_1e18 / ovf_1e20: finite=True zero_frac=1.0000 rel_l2_vs_fp64=1.000000
  10x prepare/connect/close driver_free_delta_MB: rank0=+0.00, rank1=+0.00 | Mixed Graph OOD: r0_bad=0 r1_bad=0
```

---

## R3-2. Group 5: Benchmark & Verifier Honesty Audit (6 KDA Defenses)

### Mathematical Formula & Methodology Audit
1. **`MBU%` (`bench_qwen35_35a3_5090_tp2.py:52`) — HONEST**: `PEAK_MEM_BW_GBS = 1792.0` (`512-bit / 8 * 28 Gbps = 1,792` SI GB/s). Byte counts include weights/KV only (excluding activations and outputs), making MBU% slightly conservative.
2. **`MFU%` (`bench_qwen35_35a3_5090_tp2.py:53`) — `suspect` (R3-S4)**: `PEAK_FP8_TFLOPS = 838.0` corresponds to RTX 5090 base boost `2407 MHz`. Live `nvidia-smi` during Probe 4 MXFP8 GEMM load measured **2835 MHz (GPU 2)**, **2797 MHz (GPU 3)**, **2872 MHz (GPU 0)**, and `gpulock` logged **2932 MHz** (`max_sm = 3090 MHz`) — **+16.2% to +21.8% higher than 2407 MHz** (`~975–1021` actual peak TF). Thus `MFU% = tflops / 838.0` overstates clock-normalized MFU by ~16–22%, and `sm_mhz` is logged ONLY in MoE 1A, not Dense Suite 2 or Attn Suite 3.
3. **Cold-L2 Rotation (`bench_qwen35_35a3_5090_tp2.py`) — `suspect` (R3-S5)**:
   - Dense Suite 2: weights are truly cold (`>= 192 MiB`), but activations `x` are not rotated (`16 MiB` stays warm in L2 at `M=4096`).
   - MoE (`max_r=16`, L323/365/390/418): when `active <= 3` (`M=1` skew or `live=1` padded bucket), `16 * active * 3.244 MB <= 155.7 MB < 192 MB`.
   - Attn Prefill 3A (`max_r=32`, L518): at `S=512..4096`, `R * kv_bytes = 8.4..66 MiB < 96 MiB L2` (**warm L2!**); `S=8192` is `132 MiB < 192 MiB`; `Q` is not rotated; SDPA baseline uses `R=1` (conservative for baseline).
   - Attn Decode 3C: `KV >= 4096` is `>= 192 MiB` (cold), while `B=1, KV=1024` caps at `max_r=256 -> 128 MiB`.
4. **`P2P GB/s` vs `56 GB/s` ceiling (`bench_p2p_comm_5090.py:362-364, 375`) — HONEST**: `nbytes / t` (`M*H*2/t` for AR, `(M/2)*H*2/t` for RS) is per-direction simultaneous full-duplex `algbw` (`= busbw` for `N=2`) vs the per-direction PCIe Gen 5 x16 effective ceiling (~55.6–56 GB/s; aggregate bidirectional is `2 * P2P GB/s`).
5. **`dFused` & `vsNCCL` (`bench_p2p_comm_5090.py:349-353`) — `suspect` (R3-S6)**: `dFused = Fused - combine` is honest incremental cost, **but** `vsNCCL = dNCCL / max(dFused, 1e-6)` reports the **delta-cost ratio**, NOT end-to-end `(+NCCL)/Fused` speedup, and explodes toward `∞` whenever overlap makes `dFused <= 0`.
6. **Table 4 FlashInfer RMSNorm A/B (`bench_p2p_comm_5090.py:287-335`) — `confirmed` (R3-C9)**: `fi_rmsnorm(out_p2p_tmp, res_tmp, ...)` mutates `res_tmp` **in-place** across 4,000 graph replays (20×200), overflowing `res_tmp` to `±Inf`/`NaN` during timing, whereas fused `fso.comm` allocates fresh out-of-place `norm_out, res_out`; zero correctness check on RMSNorm.
7. **NCCL Fairness (`bench_p2p_comm_5090.py`)**: Same CUDA Graph, warmup, and barriers as P2P (`x_nccl_buf = zeros` prevents Inf overflow), logs `NCCL_CUMEM_ENABLE`, but does not sweep `0` vs `1` sensitivity and never checks `out_fused` vs `out_nccl` or FP64.

### 6 KDA Verifier Defenses Gap Matrix (Round-3 Files)

| KDA Defense | `bench_qwen35_35a3_5090_tp2.py` | `bench_p2p_comm_5090.py` | `tests/test_comm_p2p_5090.py` |
|---|---|---|---|
| **D1. Hidden / Fresh Random Seeds & Shapes** | **FAIL** — fixed seeds & fixed Qwen3.5 shapes | **FAIL** — fixed seeds & shapes | **PARTIAL** — fixed seeds, only `H=2048/4096` (missed varying-`H` R3-C1!) |
| **D2. Strict API / Contract & Error Enforcement** | **FAIL** — no assertions, prints metrics only | **FAIL** — no RMSNorm check, no `out_nccl` check | **PARTIAL** — lacks odd-M RS / non-mult-8 H refusal, `out=x`, `SYNC_MODE=0` tests |
| **D3. Post-Timing In-Place OOD Mutation + Graph Replay** | **FAIL** — zero post-timing replay check | **FAIL** — zero post-timing OOD replay check | **PASS** — strong in-place OOD graph mutation test |
| **D4. Adversarial Edge & OOD Distributions** | **FAIL** — Gaussian only; skips correctness on MoE `M>256`/1B/1C/1D | **FAIL** — Gaussian only (Table 4 overflows `res_tmp`!) | **PARTIAL** — strong 1M-iter + skew stress, lacks all-`-1`, dup-slots, varying-`H`, extreme RMSNorm |
| **D5. Strict Elementwise + Cosine + Finite Gates** | **FAIL** — prints `cos`/`rel_l2` with zero `assert` | **FAIL** — `torch.equal(fused, p2p_sep)` only (no ref check!) | **PASS** — bit-exact AR/RS & cross-rank identity |
| **D6. High-Precision FP64 Reference** | **FAIL** — BF16/FP32 reference only | **FAIL** — none | **FAIL** — FP32 reference only (missed R3-S1 FP32 `r*r` overflow & 1-ULP gap) |

---

## R3-3. Concrete Tighten-Only Fix Proposals & Estimated RTX 5090 Perf Impact

> **Policy**: Per audit rules, NO kernel, runtime, test, or benchmark file was modified. All fixes below are concrete proposals awaiting user confirmation.

| Finding | Concrete Minimal Fix | Est. RTX 5090 Perf Impact |
|---|---|---|
| **R3-C1 (P2P varying-`H` slot collision)** | Pass fixed `layout.slot_bytes` (and fixed `layout.row_bytes` for `cta_stage_base_row`) into `p2p_allreduce_sm120` & `moe_combine_p2p_sm120` instead of recomputing `stage_rows * H * 2` (or require `hidden == comm.hidden` in `_check_comm`). | **0.0%** (replaces 1 `mul` with a kernel arg) |
| **R3-C2 (`dense_smallm` Pre-PDL RAW hazard)** | Move `pdl_prologue(pdl, tidx, 1)` BEFORE `_rt1_preload8`/`_rt2_preload4` in all 8 `dense_smallm.py` kernels (or default-off Pre-PDL preload unless caller explicitly marks weights static/read-only via an opt-in API). | **~0–2% at M=1..16** when overlapped with prior PDL kernel; **0.0%** standalone |
| **R3-C3 (`moe_topk_from_logits` `expert_map[0x7FFFFFFF]` crash)** | Guard `moe_glue.py:430-431`: `if has_expert_map != 0: eid = expert_map[eid] if eid < E else expert_map[E]`. | **0.0%** (1 branch in epilogue) |
| **R3-C4 (`q_scales` / `k_chan_scale` misaligned crash)** | In `_attn_ops.py`, validate 4B alignment (or `.clone()` into 16B-aligned temp) when `D >= 128` (`q_scales.data_ptr() % 4 != 0`). | **0.0%** on aligned inputs |
| **R3-C5 (Raw `o_partial` unaligned silent drop)** | In `_attn_ops.py:394-396`, call `require_out_aligned(o_partial, ..., 16)` when `has_sync == 0` (raise instead of cloning and discarding). | **0.0%** |
| **R3-C6 (Attn exponent-folding + `scale=0` tail drop)** | Replace `fma(s, scale_log2, 8.0 - new_max * scale_log2)` with `(s - new_max) * scale_log2 + 8.0` and explicitly zero-mask padded positions (`p = 0.0`) before `fma`. | **~0% on decode** (hidden behind MUFU `ex2.approx` & memory BW) |
| **R3-C7 & R3-C8 (`linear_fp8` `check=False`, missing scale checks)** | Validate `sx`/`sw` shape/numel in `linear_mxfp8_raw` & `linear_mxfp8_grouped_masked`; validate power-of-2 scales in `linear_fp8`/`linear_qx` (or document strict UE8M0 contract + async device trap). | **0.0%** (host shape check < 100 ns) |
| **R3-C9 & R3-S4/S5/S6/S7 (Benchmark & verifier hardening)** | (1) Fix Table 4 `fi_rmsnorm` to copy `res_tmp` or reset per replay + verify vs FP64; (2) report BOTH base-spec MFU% (`838 TF`) AND actual-clock MFU% (`838 * sm_mhz / 2407`) in all suites; (3) raise `max_r` so Prefill 3A / MoE low-active / Decode `KV=1024` exceed `192 MiB`; (4) print end-to-end `(+NCCL)/Fused` alongside `dFused`; (5) add varying-`H`, FP64, and `SYNC_MODE=0` tests to `test_comm_p2p_5090.py`. | **0.0%** on production kernels |

---

## R3-4. Group A Remediation & RTX 5090 Re-Verification Log (Post-Confirmation)

Following user confirmation, all **6 Group A newly introduced confirmed defects (`R3-C1`, `R3-C2`, `R3-C3`, `R3-C4`, `R3-C5`, `R3-C9`)** were remediated and re-verified on RTX 5090 (GPUs 2 / 2,3) with **ALL 6/6 AOT Build Gates PASS (69/69 kernels, `STACK=0, LOCAL=0, REG<=cap`)**:

| ID | Root Cause & Surgical Fix | Before (RTX 5090 Probe) | After (RTX 5090 Re-Verification) | Perf Impact |
|---|---|---|---|---|
| **R3-C1** | Threaded fixed `slot_hidden = comm.hidden` into all 4 `comm_p2p.py` kernels (`manifest_comm.py`, `_comm_ops.py`, `comm/__init__.py`) and addressed BAR1 staging via `((ep & slot_mask) * stage_rows + cta_row_base) * (slot_hidden * 2)`; decoupled RS local combine in Consumer to drop `moe_combine_p2p_sm120` to `REG=56/64, STACK=0`. | `probe_r3_comm_varyh_repro.py`: **8/400 cycles (3,264 elems) silently corrupted** at zero skew | `probe_r3_comm_varyh_repro.py`: **0/1,200 cycles corrupted** (`A/B/C = 0 elems`); `probe_r3_comm_p2p.py` varying-`H` **0/500 & 0/60**; `test_comm_p2p_5090.py` **ALL PASS** | **0.0%** (`M=1 dFused=1.28 µs`, `M=8192 AR=49.71 GB/s`) |
| **R3-C2** | True root cause matched `0.3.0` `CHANGELOG.md:59` & `docs/api/dense.md:671-678` (*Weight-Handle Rule*): standalone SM120 quantizers in `kernels/sm120/quant.py` (`quantize_1x32_{fp32,packed}`, `quantize_1x128_{fp32,packed}`) were early-releasing PDL at entry (`release_at_start=1`). Changed standalone quantizers to `pdl_prologue(pdl, tidx, 0)` (plain completion) while preserving `dense_smallm` read-only weight prefetch before `pdl_wait_fence()`. | `probe_r3_dense.py` (`FSO_DISABLE_PDL=0`): **199/200** (`M=8 N=128`), **16/200** (`M=1 N=2048`) silently corrupted | `probe_r3_dense.py` (`FSO_DISABLE_PDL=0`): **0/2,000 corrupted (`worst_err=0.0`) across all 10 shapes** | **FASTER (+1.4% geomean)**: Dense TP=2 78-cell geomean vs `0.3.0` rose **`1.127× -> 1.143×`** (`shared_gate_up M=512: 10.94 -> 8.38 µs`) |
| **R3-C3** | Added `if eid < E: eid = expert_map[eid] else: eid = -1` guard in `kernels/sm120/moe_glue.py:430-434`. | `probe_r3_moe.py`: **100% CUDA illegal memory access crash (`rc=1`)** on `all_neginf`, `all_nan`, and `< topk` valid logits w/ `expert_map` | `probe_r3_moe.py`: **`rc=0` PASS** on all 3 cases (cleanly returns `-1` for invalid slots) | **0.0%** (`REG=38/64, STACK=0`) |
| **R3-C4** | Added 4-byte alignment cloning for `q_scales` & `k_chan_scale` (and 16B checks for `q_fp8`, `k_pool`, `v_pool`) in `python/fish_scales_ops/_ops/_attn_ops.py:368-383`. | `probe_r3_attn_decode.py`: `q_scales` (`ptr%4=1, D=128`) crashed **`rc=1`** (`cudaErrorMisalignedAddress`) | `probe_r3_attn_decode.py`: **`rc=0 SUBPROCESS_OK finite=True`** | **0.0%** on aligned inputs |
| **R3-C5** | Added post-launch copy-back to caller `o_partial`/`m_partial`/`l_partial` when `ns > 1 and has_sync == 0` and an aligned clone was allocated in `_attn_ops.py:465-471`. | `probe_r3_attn_decode.py`: `o_partial` (`ptr%16=4, has_sync=0`) **`SILENT_DROP=True`** | `probe_r3_attn_decode.py`: **`m_partial_updated=True, SILENT_DROP=False`** | **0.0%** on aligned/plan paths |
| **R3-C9** | Fixed `bench/bench_p2p_comm_5090.py` Table 4: added full-scale `O(1)` FP64 RMSNorm correctness assertions (`res_out` bit-exact, `norm_out cos > 0.9999`), scaled timing copies to normal BF16 `1e-4` with per-pass `res_tmp` reset + post-timing `torch.isfinite` assertions for all arms, and printed both `e2e` (`(+NCCL)/Fused`) and `dRatio` (`dNCCL/dFused`) in Table 1. | Table 4 `res_tmp` overflowed to `±Inf/NaN` across 4,000 graph replays with zero correctness check | `bench_p2p_comm_5090.py` **PASS** (all FP64 + `isfinite` assertions pass; `MegaFused` now wins at all `M=1..2048`, incl. `M=256 +0.82 µs` & `M=2048 +6.88 µs`) | Benchmark only |
