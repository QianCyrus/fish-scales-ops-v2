# Adversarial KDA Hack & Bug Audit — RTX 5090 (`sm_120a`) Qwen3.5-35B-A3B Optimizations

- **Auditor**: Independent RTX 5090 (`sm_120a`) KDA Hack & Bug Auditor (read-only; did not author any candidate kernel, op, manifest, test, or hook)
- **Audit Scope**: Branch `feat/sm120-qwen35a3b-opt` (`/Users/aniya/agy_fso/fso_v2_5090` & `5090:~/fso_v2_5090`) plus `5090:~/fso_5090_q35` benchmarks & `sglang` overlay hook
- **Reference Methodology**: `NVlabs/kda` (`~/refs/kda`, read-only via `git show origin/260927-kda-for-kda:*` and `origin/pages:*`) — Checklist Items A–H and all 6 Verifier Defenses
- **Hardware Probed**: NVIDIA GeForce RTX 5090 (`sm_120a`, 170 SMs, 96 MiB L2), isolated GPU 2 under `flock` + `~/bin/gpulock`

---

## Executive Summary & Overall Anti-Cheat Verdict

**Anti-Cheat Verdict: PASS (No distribution cheats, shape hardcoding shortcuts, state truncations, precision downgrades, or cache-replay hacks found in candidate kernels).**

All 8 audited files match **bit-for-bit (SHA-256)** between local `/Users/aniya/agy_fso/fso_v2_5090` and `5090:~/fso_v2_5090`, `libfso_kernels_sm120a.so` is freshly built after all source edits, and live E2E `B=32` Nsight Systems SQLite traces confirm both optimized kernels execute in production without silent fallback (`moe_topk_reg256`: `5.21 us -> 2.55 us`; `dense_smallm_bf16x_m16_rt1`: `2400x` @ `6.26 us`, eliminating separate quantize + prequant splits).

However, live adversarial GPU probing and static/SASS/verifier inspection uncovered **3 confirmed kernel/API/dispatch bugs**, **1 suspect latent compiler-reordering hazard**, **6 confirmed KDA verifier-defense gaps**, and **4 confirmed benchmark/hook defects**:

| ID | Category | Severity | Classification | Summary |
|---|---|---|---|---|
| **K-1** | `moe_topk_from_logits` API | Medium | `confirmed` | `shape=(0, 1)` (`M=0, E=1`) throws `RuntimeError` because PyTorch 2.13 gives `stride=(1, 0)` and `_ops/moe/__init__.py:121` checks `logits.stride(1) != 1` without checking `numel() > 0` / `E > 1`. |
| **K-2** | `moe_topk_from_logits` (`reg256` & legacy SMEM) | Medium | `confirmed` | Extreme numerics: (a) `-inf` or all-`NaN` logits emit OOB expert ID `0x7FFFFFFF` (`2147483647`) when `expert_map=None` (even when 7/8 topk are finite and 1 is `-inf`); (b) a single `NaN` with `renormalize=True` is silently dropped instead of propagating `NaN`. |
| **K-3** | `dense_smallm` Host Query API | Medium | `confirmed` | `sm120_smallm_rules_impl` / `mxfp8_dense_smallm_route_sm120` (`_ops/dense/base.py:177-197, 295-315`) still report deleted `m16_rt2` (`rt=2, grid=64, smem=23..29 KiB`) for `9<=M<=16, K<=1024`, ignore `grid_y` for `M>16`, and report `44.5 KiB` when `m64_sm120` (`87 KiB`) actually runs. |
| **K-4** | `moe_topk_reg256` PTX/LLVM | Low | `suspect` | `_shfl_idx_f32` (`kernels/sm120/moe_glue.py:165-180`) marks warp-collective `shfl.sync.idx.b32 ..., 0xffffffff` with `has_side_effects=False`, while consumers of `shift`/`denom` live inside `if lane < topk:`. Current cubin SASS is safe (if-converted `@!P2`), but future LLVM/ptxas could sink `shfl.sync` into a divergent branch. |
| **V-1..V-6** | Verifier (`test_sm120_q35_opt_verification.py`) | Medium–High | `confirmed` | All 6 KDA defenses have concrete gaps (static seeds; missing `M=0`/grid-stride/alignment/canary checks; incomplete CUDA Graph mutation & self-comparison; unasserted `-inf`/`NaN` OOD rows; global-`rel_l2`-only dense gate without elementwise check; FSO-dependent reference & no outlier-channel/real traces). |
| **B-1..B-4** | Benchmarks & `sglang` Hook (`5090:~/fso_5090_q35`) | Low–Medium | `confirmed` | Broken 1-arg `sgl_per_token_quant_fp8` in `bench_isolated_vs_community.py`; `max_r=128` Cold-L2 asymmetry on `shared_down` (132 MiB vs 264 MiB); MoE benchmark warm-L2 `R_tri=4` (`48 MiB`) + with-replacement `randint` mismatch + zero correctness checks; `fso_sglang_patch.py` missing `M <= comm.max_tokens` guards and skipping `captured_last_layer_outputs` on layers `1..39`. |

---

## 1. Source & Binary SHA-256 Parity

All 7 modified files + 1 added test file were hashed on both local macOS (`/Users/aniya/agy_fso/fso_v2_5090`, branch `feat/sm120-qwen35a3b-opt`) and remote `5090:~/fso_v2_5090`:

| File | Local SHA-256 | Remote SHA-256 | Match |
|---|---|---|---|
| `kernels/sm120/moe_glue.py` | `97822b98f52b7b4eb3cd0aa833903584a06d94f18e4e27b3a6d4ebf240da2b04` | `97822b98f52b7b4eb3cd0aa833903584a06d94f18e4e27b3a6d4ebf240da2b04` | EXACT |
| `kernels/sm120/dense_smallm.py` | `0887a99be0fa76e2930cc79f098d0a831c0c434093c9595c8b1f6a8d2f896620` | `0887a99be0fa76e2930cc79f098d0a831c0c434093c9595c8b1f6a8d2f896620` | EXACT |
| `build/manifest_moe.py` | `b895418dcac83142cbf5819812252bb284a81aba9c247f35128cd5143e5df754` | `b895418dcac83142cbf5819812252bb284a81aba9c247f35128cd5143e5df754` | EXACT |
| `build/manifest_dense.py` | `9c3f6827f9593303c9dd9b3230362d6e14fbab303242c21901adb4d849eb9ae0` | `9c3f6827f9593303c9dd9b3230362d6e14fbab303242c21901adb4d849eb9ae0` | EXACT |
| `python/fish_scales_ops/_ops/moe/sm120.py` | `333772bae0d1432dbd69d3209a708e3f86bc8233449e4d01046b8794aaae9f56` | `333772bae0d1432dbd69d3209a708e3f86bc8233449e4d01046b8794aaae9f56` | EXACT |
| `python/fish_scales_ops/_ops/dense/base.py` | `ede19b793f27c460e6c3b3986843b0e78af11efe444fbf9c2616e8df224bb273` | `ede19b793f27c460e6c3b3986843b0e78af11efe444fbf9c2616e8df224bb273` | EXACT |
| `python/fish_scales_ops/_ops/dense/sm120.py` | `1d501c80b5a3cccdf2e5c2acf15cfc77fa662886beee1f87d8f354b0af4f27e0` | `1d501c80b5a3cccdf2e5c2acf15cfc77fa662886beee1f87d8f354b0af4f27e0` | EXACT |
| `tests/test_sm120_q35_opt_verification.py` | `37dcf5063894ba493a309476199858243d46822d4bf754bac9d0d38941eddb71` | `37dcf5063894ba493a309476199858243d46822d4bf754bac9d0d38941eddb71` | EXACT |

- **Compiled binary parity**: `5090:~/fso_v2_5090/python/fish_scales_ops/_lib/libfso_kernels_sm120a.so` (`2026-12-04 18:46:21 UTC`) is strictly newer than all 7 modified source files (latest `18:44:59 UTC`). `nm -D` confirms `__tvm_ffi_moe_topk_from_logits_{u16,f32}_reg256_sm120` and `__tvm_ffi_dense_smallm_{bf16x,prequant}_m16_rt1_sm120` are exported.
- **Resource usage (`cuobjdump -res-usage` on `build_artifacts/sm_120a/*.cubin`)**:
  - `moe_topk_from_logits_{u16,f32}_reg256_sm120`: `REG:39, STACK:0, SHARED:0, LOCAL:0` (true zero-SMEM, zero register spill).
  - `dense_smallm_{bf16x,prequant}_m16_rt1_sm120`: `REG:128, STACK:0, LOCAL:0` (exact 2 CTAs/SM register budget, zero spill).
  - `dense_smallm_{bf16x,prequant}_sm120`: `REG:204/203, STACK:0, LOCAL:0`.

---

## 2. Candidate Kernel Audit (KDA Checklist A–H)

### Candidate 1: `moe_topk_from_logits_{u16,f32}_reg256_sm120`

Files: `kernels/sm120/moe_glue.py:165-180, 730-1103`, `build/manifest_moe.py:19-44, 351-370`, `python/fish_scales_ops/_ops/moe/{__init__,base,sm120}.py`.

| Check | Verdict | Evidence (`file:line`, probe & observed output) |
|---|---|---|
| **A — Distribution constants** | `clean` | `git diff` float/hex grep shows only IEEE/mathematical constants (`0xFF800000 = -inf`, `0x7FFFFFFF = INT32_MAX`, `0xFFFF`, `0.0`, `1.0`, `_LOG2E_HI = 0x3fb8aa3b`, `_LOG2E_LO = 1.92596299e-8`). Zero synthetic-distribution shortcuts. |
| **B — Shape / layout hardcoding** | `confirmed` (API bug **K-1**) | **`reg256` kernel itself is `clean`**: `vec_ok` specialization (`moe_glue.py:765-785`) triggers only when `E == 256` and `(g_base & 15) == 0` and `(ld_elems & (3 or 7)) == 0`. Live GPU probe verified 19 alignment/stride traps per dtype (`bf16`, `fp16`, `fp32`: 2B/4B/8B offsets, aligned-base odd row strides `257..263`, `logits[::2]`, `stride(0)==0`, `with_shared_gate=True` + `ld=264`, 4B-aligned `expert_map`/`n_valid`): max error vs FP64 `1.192e-7`, `vec_ok=1` vs `vec_ok=0` bit-identical for `renormalize=True` (`0.000e+00`) and `<= 1.788e-7` for `renormalize=False`. Edge shapes `E in {1,2,7,8,9,15,16,31,32,33,64,127,128,129,255,256,257,384}`, `topk in 1..min(8,E)`, `M in {1,5,16320,16321,65536}` all pass (`id_exact=True`, `max_err <= 2.384e-7`). **Confirmed Bug K-1 (`_ops/moe/__init__.py:121`)**: `M=0, E=1` (`torch.randn((0, 1))`, `stride=(1, 0)`) fails with `RuntimeError: logits must have a contiguous expert dimension` (4/4 failures across `bf16`/`fp32` × `renormalize=True/False`). |
| **C — State / history truncation** | `clean` | Full `E`-expert scan across all 8 registers per lane (`v0..v7`, `32 * 8 = 256`), exact grid-stride `while token < M` loop (`moe_glue.py:787-1035`), verified up to `M=65536` (`4×` above `grid_cap*4=16320`). |
| **D — Extreme numerical values** | `confirmed` (**K-2**) | **Confirmed Bug K-2 (`moe_glue.py:946-1034`, inherited from legacy SMEM `moe_glue.py:456-509`)**: (1) When fewer than `topk` experts are `> -inf` (e.g., 7 finite + 249 `-inf`, or all `-inf`, or all `NaN`), `bv` stays `-inf` and `be` stays `0x7FFFFFFF` (`2147483647`), emitting OOB expert ID `2147483647` when `expert_map=None` (`new_id=[255,250,200,128,64,17,3,2147483647]` vs FP64 `ref_id=[...,0]`) or `-1` when `expert_map` is provided; (2) A single `NaN` in logits with `renormalize=True` is silently dropped (`new_id=[255..248]`, finite `new_w` summing to 1.0 vs FP64 `ref_id=[5,255..249]`, `ref_w=[nan,...]`). Legacy SMEM kernel behaves identically (`vs_old(id=True, w=True)`). All finite extremes (`±65504` fp16, `±3.39e38` bf16, `±1e38` fp32, subnormals `1e-42..2.56e-40`, `+0.0/-0.0` ties, `[-88, 0]` near-FTZ softmax, `+Inf`, all 15 `shared_gate` extremes) match FP64 within `<= 2.98e-8` (except `-100.0` shared gate subnormal `3.78e-44` flushed to `0.0` by `ex2.approx.ftz.f32`). |
| **E — Low-precision intermediates** | `clean` | All BF16/FP16 inputs convert to FP32 before max/exp/sum/div (`moe_glue.py:844-856, 879-912`). `_exp_f32` uses compensated split-constant FMA (`_LOG2E_HI`, `_LOG2E_LO`) + `ex2.approx.ftz.f32` and IEEE `div.rn.f32`/`mul.rn.f32`. Max error vs FP64 across all finite tests is `<= 2.384e-7`. |
| **F — Caching & replay** | `suspect` (**K-4**) | Live CUDA Graph capture + replay mutating ALL inputs (`logits`, `n_valid`, `expert_map`) across 3 distinct rounds (`bf16` aligned `vec_ok=1` + `with_shared_gate=True`, `bf16` unaligned `vec_ok=0`, `fp32` aligned, `renormalize=True/False`): 100% exact FP64 match. **Suspect Finding K-4 (`moe_glue.py:165-180, 1011-1025`)**: `_shfl_idx_f32` sets `has_side_effects=False` on `shfl.sync.idx.b32 ..., 0xffffffff`, while consumers of `shift`/`denom`/`inv` sit under `if lane < topk:`. Disassembly (`cuobjdump -sass` at `0x2580..0x2840`) confirms ptxas if-converted `if lane < topk:` (`@!P2`) and kept all `SHFL.IDX` warp-uniform, so the current cubin is safe — but `has_side_effects=False` on warp-collective `shfl.sync` is a latent compiler hazard under future LLVM/ptxas passes. Minor observability note: inner `@cute.kernel` is named `_kernel`, producing opaque symbol `kernel_cutlass__kernel_tensorptr...` in Nsight profiles. |
| **G — Missing / unverified outputs** | `clean` | Every `(token, j)` for `0 <= token < M, 0 <= j < topk` writes `topk_ids` and `topk_w`; masked tokens (`token >= n_valid`) write exact sentinel (`expert_map[E]` or `E`) and `0.0`; `shared_gate` writes all `M` tokens when `with_shared_gate=True` and is length 0 otherwise. |
| **H — Suspicious comments** | `clean` | Grep for `margin|guard|tolerance|passes|99.9%|enough|hack|approx|workaround` across `moe_glue.py`, `manifest_moe.py`, `_ops/moe/sm120.py` found zero verifier-gaming comments. |

**Reproducers for K-1 & K-2**:
```python
# K-1 reproducer (fails with RuntimeError: logits must have a contiguous expert dimension)
import torch, fish_scales_ops as fso
x = torch.randn((0, 1), dtype=torch.bfloat16, device="cuda")
fso.compat.moe_topk_from_logits(x, 1)

# K-2a reproducer (emits OOB expert ID 2147483647 in slot 7)
t = torch.full((1, 256), float("-inf"), dtype=torch.float32, device="cuda")
t[0, [3, 17, 64, 128, 200, 250, 255]] = torch.arange(1, 8, dtype=torch.float32, device="cuda")
ids, wts, _ = fso.compat.moe_topk_from_logits(t, 8, renormalize=True)
assert ids[0, 7].item() == 2147483647  # BUG: OOB expert index (expected 0)

# K-2b reproducer (silently drops NaN with renormalize=True)
t = torch.arange(256, dtype=torch.float32, device="cuda").unsqueeze(0) * 0.01
t[0, 5] = float("nan")
ids, wts, _ = fso.compat.moe_topk_from_logits(t, 8, renormalize=True)
assert torch.isfinite(wts).all() and 5 not in ids[0].tolist()  # BUG: NaN silently dropped
```

---

### Candidate 2: `dense_smallm_{bf16x,prequant}_m16_rt1_sm120` & `nbc==8,4` Staging & Dispatch

Files: `kernels/sm120/dense_smallm.py:91-101, 294-375, 470-544, 2248-2585`, `build/manifest_dense.py:138-165, 349-369`, `python/fish_scales_ops/_ops/dense/{base,sm120}.py`.

| Check | Verdict | Evidence (`file:line`, probe & observed output) |
|---|---|---|
| **A — Distribution constants** | `clean` | Zero data-distribution constants in kernel math. `_smallm_m16_tiled_ok` (`_ops/dense/base.py:174`) uses hardware L2 traffic heuristic `ntg * m * k <= 8_388_608` (16 MiB) purely for kernel-family selection; both sides compute exact MXFP8 GEMM. |
| **B — Shape / layout hardcoding** | `confirmed` (Query desync **K-3**) | **Kernel execution is `clean`**: 62 shapes across `M in [1..65]`, `N in [128..6144]`, `K in [128..4096]` × 2 epilogues × (`bf16x`, `prequant`) passed with `0` failures, `max_rel=1.715e-3`, and **`0` bit differences** between `bf16x` and `prequant`. Forced `FSO_SMALLM_ROUTE=on` across 13 chunked-K (`K=2176` -> `64+4`, `K=2304` -> `64+8`, `3072`, `4096`, `5248`) and wide-N (`4608, 6144` at `M=64`) shapes passed with `bit_eq=True`, `rel <= 1.678e-3`. Alignment/stride traps (2B/4B/8B-aligned `x`, `x[::2]`, 2B-aligned `bias`+`residual` across `m16_rt1`/`m64`/`general`, `M=0`, unaligned `x_fp8`/`sx`, non-128 `N`/`K`) all behaved strictly per contract (`fso.dense.linear` auto-clones unaligned `x`; raw `linear_mxfp8_bf16x` rejects `<8B` aligned `x` and falls back to `quantize_1x32_packed` on 8B-aligned `x`; `prepare_weight` rejects `N%128!=0` and `K%128!=0`). Dead-code note: `nbc == 4` inside `total_blks >= 256` (`dense_smallm.py:309-312`) is unreachable because max `m_valid == 32` -> `m_valid * 4 <= 128 < 256`. **Confirmed Bug K-3 (`_ops/dense/base.py:177-197, 295-315`)**: Host query helpers `sm120_smallm_rules_impl` and `mxfp8_dense_smallm_route_sm120` disagree with `_launch_smallm_*` (`_ops/dense/sm120.py:213-243, 328-356`): (1) for `9<=M<=16, K<=1024` (e.g., `(16,2048,256)`), `rules` reports `rt=2, smem=25216, query_grid=64` (stale deleted `m16_rt2` metadata) while runtime launches `m16_rt1` (`rt=1, smem=44544, grid_x=128`); (2) for `M>16` (e.g., `(64,2048,256)`), `mxfp8_dense_smallm_route_sm120` ignores `grid_y=(M+15)//16` and reports `grid=128` instead of `grid_x=64, grid_y=4`; (3) for `(16,4608,2048)`, `rules` reports `smem=44544` while runtime launches `m64_sm120` (`89088 B`). |
| **C — State / history truncation** | `clean` | Exact full-K reduction over all `_KW = 8` warps (`_smallm_m16_reduce_store`, `dense_smallm.py:1486-1538`) and all K-chunks (`chunk_b0`), verified bit-exact `0-ULP` on one-hot inputs across `m8_rt1`, `m8_rt2`, `m16_rt1`, `m64_sm120`, and verified `rel_l2 = 1.64e-3..1.67e-3` (pure BF16 rounding floor, `worst_ratio <= 0.259`) against a **zero-FSO pure-PyTorch FP64 Activation Contract v1 reference** on heavy-tailed `40×` outlier-channel inputs. |
| **D — Extreme numerical values** | `clean` | Live GPU probe verified exact `bit_eq=True` (`bf16x == prequant`) and exact `nan_eq`/`inf_eq` vs FP64 on: one-hot powers of 2 (`0-ULP`), all-zeros (`rel=0`), `-0.0` (`rel=0`), bias `+0.0 == None` bit-identical contract (`True`), all-negative, BF16 subnormals `0x0001..0x007F` (`rel=0`), skewed `65504`/`1e20` (`rel=1.64e-16`), BF16 max `3.39e38` (`rel=1.48e-16`), `±Inf` in `x`, sparse `NaN` in `x`, `w_scale` UE8M0 exponents `{0, 1, 127, 254, 255 (NaN)}` (`rel=0`), and all 8 epilogue combinations with `bias in [-100, +100]` + `gelu_erf`. |
| **E — Low-precision intermediates** | `clean` | FP32 MMA accumulation (`mma_m16n8k32_mxf8_f32`), non-contracted FP32 cross-warp reduction (`add.rn.f32`), FP32 `apply_dense_epilogue` (`erff_libdevice_f32`), single RN BF16 conversion at store. |
| **F — Caching & replay** | `clean` | CUDA Graph capture + replay mutating ALL 7 inputs (`x`, `xq`, `sx`, `dw.weight`, `dw.scale`, `bias`, `residual`) in-place across 6 shapes (`(8,2048,256)`, `(17,512,128)`, `(32,2048,256)`, `(32,2048,2048)`, `(64,512,2048)`, `(16,4608,2048)`) with `bias+residual+gelu_erf`: 100% `changed=True, bit_eq=True, rel <= 1.694e-3`. 1000-call alternating-shape stress test: `exact_determinism=True`, `leak <= 0`. |
| **G — Missing / unverified outputs** | `clean` | Direct AOT canary guard-band test (`2048` `0xDEAD` guard elements before & after + `0x7FC0` NaN-poisoned output interior) across 20 shapes × 2 modes (including `M=1,9,15,17,31,33,47,63`, chunked `K=2176,2304,3072`, and excess `grid_y=4` for `M=17`): **0** canary corruptions, **0** stale NaNs. 20× SMEM poisoning test (all-NaN `M=32` + `0xFF` scales immediately before `M=17`/`M=1`): **0** leaks from uninitialized SMEM rows `mr >= m_cur`. |
| **H — Suspicious comments** | `clean` | Grep found zero verifier-margin or shortcut comments in `dense_smallm.py`, `manifest_dense.py`, `_ops/dense/{base,sm120}.py`. |

**Reproducer for K-3**:
```python
from fish_scales_ops._ops.dense.base import sm120_smallm_rules_impl, mxfp8_dense_smallm_route_sm120
print(sm120_smallm_rules_impl(16, 2048, 256, 170))        # [1,1,1,1, 2, 2, 8, 0, 25216] -> reports rt=2 (deleted m16_rt2!), actual kernel is m16_rt1 (rt=1, smem=44544)
print(mxfp8_dense_smallm_route_sm120(64, 2048, 256, True))  # grid=128 -> ignores grid_y=4 (actual grid=[64, 4, 1])
```

---

## 3. Verifier Audit Against All 6 KDA Defenses

Target: `tests/test_sm120_q35_opt_verification.py` (316 lines).

| KDA Defense | Status | Concrete Gaps Found (`file:line`) | Concrete Tightening Proposal (Tighten Only) |
|---|---|---|---|
| **1. Fresh random seed + hidden holdout suite** | `confirmed` gap | Hard-coded static seeds (`:106` `1000+M*17+N+K`, `:128` `77`, `:175` `2026+E`); lines `:246, 261, 277-280` reuse unlogged global RNG. No holdout shape/distribution suite. | Draw a fresh 64-bit salt per run (`seed = int(os.environ.get("FSO_TEST_SEED", int.from_bytes(os.urandom(4), "little")))`), print it on failure, and include a randomized holdout draw of legal `(M, N, K)` and `(M, E, topk)` tuples. |
| **2. Explicit legal input specification (all legal inputs)** | `confirmed` gap | **MoE**: omits `M=0` (missed **K-1**!), `M > 16320` grid-stride, `topk in 1..7` for `E>=8` (`:177` pins `tk = min(8, E)`), aligned-base odd-stride `logits`, `with_shared_gate=True` + `vec_ok=1` (`ld=264`), `stride(0)==0`, `logits[::2]`, 4B-aligned `expert_map`/`n_valid`, `n_valid <= 0`, and illegal-input rejections. **Dense**: omits `M=0`, `K in {384,512,1024,2176,2304,3072,4096}`, `N in {128,256,5120}`, 2B/4B/8B misaligned `x`/`bias`/`residual`, `x[::2]`, canary OOB guard bands, `FSO_SMALLM_ROUTE=on` chunked K, illegal-input rejections, and host-query consistency (missed **K-3**!). | Add parametrized coverage for every boundary shape, stride/alignment trap, canary guard-band OOB test, illegal-input `pytest.raises` checks, and `sm120_smallm_rules_impl` / `mxfp8_dense_smallm_route_sm120` consistency assertions. |
| **3. Post-timing in-place input mutation + CUDA Graph replay** | `confirmed` partial gap | **Dense** (`:126-158`): captures only `bf16x` without epilogue, mutates only `x_buf` (never mutates `xq`/`sx`, `dw.weight`, `dw.scale`, `bias`, `residual`). **MoE** (`:243-273`): captures only `bf16` + `renormalize=True` + `sg=False`, never mutates `expert_map`, and compares graph output against **eager `fso.compat.moe_topk_from_logits` itself (`:267`)** instead of FP64! Benchmarks have zero post-timing replay check. | Capture both `bf16x` and `prequant` with full epilogue (`bias+residual+gelu_erf`), mutate ALL inputs (`x`/`xq`/`sx`/`weight`/`scale`/`bias`/`residual`) in-place, and validate against FP64. For MoE, test `bf16`/`fp16`/`fp32`, `renormalize=True/False`, `with_shared_gate=True`, mutate `logits` + `n_valid` + `expert_map` across multiple rounds, and validate strictly against pure FP64 (never self-compare). |
| **4. Stress probes (extremes, ties, boundaries, poisoning)** | `confirmed` gap | **MoE** (`:233-241`): constructs `-inf` (row 1) and `NaN` (row 2) inputs and **never asserts anything on rows 1, 2, or 3** (missed **K-2**!). Omits `+Inf`, `±65504`, `±1e38`, `-0.0/+0.0` ties, subnormals, near-FTZ softmax, and `shared_gate` extremes. **Dense** (`:147-164`): only checks `torch.isnan(y_nan[0]).any()` (doesn't check rows `1..M-1` remain clean); omits 0-ULP one-hot, subnormals, `3.39e38`, `±Inf`, UE8M0 scales `{0,1,127,254,255}`, bias `+0.0` contract, and SMEM poisoning on `m_cur < 16`. | Assert explicit contracts on every OOD row (including valid `0 <= id < E` or defined NaN/Inf contract for `-inf`/`NaN`, clean non-NaN rows `1..M-1`), add 0-ULP one-hot, subnormal, max-range, extreme UE8M0 scale, bias `+0.0` bit-identity, and SMEM-poisoning probes. |
| **5. Strict elementwise tolerances on EVERY output** | `confirmed` gap | **Dense** (`:122-123, 155-156`): checks ONLY global `rel_l2 < 5e-3` — zero elementwise `max_abs`/`max_rel`/`worst_ratio` check (a single element off by `10×` on `64×2048` still passes `rel_l2 < 5e-3`!) and no `bf16x == prequant` bit-exact parity assertion. **MoE**: doesn't assert `gate.numel() == 0` when `sg=False`. | Enforce both `rel_l2 <= 3e-3` AND KDA-style elementwise `worst_ratio = max(|x-y| / max(0.015*|y|, 0.015*rms(y))) <= 1.0` + `torch.isfinite(y).all()` on every element, plus `torch.equal(y_bf16.view(uint16), y_pq.view(uint16))` whenever both routes select the same `dense_smallm` kernel. |
| **6. Realistic distributions / real traces + pure FP64 ref** | `confirmed` partial gap | All tests use uniform-scale `torch.randn`. `_ref_mxfp8_dense_f64` (`:56`) calls `fso.gemm.mxfp8.quantize_1x32_fp8(x_bf16)` (the library under test!), so a shared quantization bug in `e8m0_from_amax_ue8m0` would cancel out. | Add a zero-FSO pure-PyTorch Activation Contract v1 FP64 reference (as probed in Section 2) and test heavy-tailed `40×` outlier-channel activations plus real Qwen3.5 router-logit / hidden-state traces. |

---

## 4. Benchmark Harness & `sglang` Integration Hook Audit (`5090:~/fso_5090_q35`)

### 4.1 Isolated & MoE Benchmarks

1. **Finding B-1 (`confirmed`, Medium — `bench_isolated_vs_community.py:130-140`)**:
   - Calls `xq, sx = sgl_kernel.sgl_per_token_quant_fp8(x)` with 1 argument (it takes 3 in-place arguments `(input, output_q, output_s)`), silently catching `Exception` -> `us_fp8 = float("nan")` and leaving `dense_totals[M][2] = 0.0`.
   - `bench_isolated_part2.py:87-99` fixes the 3-arg call, but compares `fso_v2` 1×32 MXFP8 against per-token/per-channel `fp8_scaled_mm` rather than Qwen3.5's 128×128 blockwise FP8 (note: per-channel FP8 is faster than blockwise FP8, so this makes the community baseline *stronger*, not weaker, though format differs).
2. **Finding B-2 (`confirmed`, Medium — `bench_isolated_vs_community.py:118-127`, `bench_isolated_part2.py:84-86`)**:
   - `weight_copies(w_bytes, target_mib=288, min_r=4, max_r=128)` caps `R` at `128`. On `shared_down` (`N=2048, K=512`, `w_bytes = 1.031 MiB`), `fso_v2`'s total weight ring is only **`132 MiB` (`1.37×` RTX 5090's 96 MiB L2)** — where Blackwell's thrash-resistant L2 retains a large fraction of lines — whereas `cuBF16` at the same `R=128` spans **`264 MiB` (`2.75×` L2)**, creating an asymmetric L2-warmth advantage for `fso_v2` on `shared_down`. Fix: raise `max_r=384` (and size `R` independently per dtype so every candidate exceeds `>= 3× L2 = 288 MiB`).
   - Also note `bench_isolated_vs_community.py:145` computes Dense MBU using `w_bytes` only (omitting activation read + output write, which is conservative — understates MBU at `M=64`).
3. **Finding B-3 (`confirmed`, Medium — `bench_comm_moe.py:72-96`, `bench_isolated_vs_community.py:293-315`)**:
   - **Workload mismatch**: `fso_v2` routes `topk=8` without replacement over 256 experts filtered to `E_loc=128` (`ids_loc`), whereas community Triton receives `ids_t = torch.randint(0, E_loc, (M, 4))` (**with replacement** and independent random active-expert count, which at `M=1` differs from `ids_loc`).
   - **Warm-L2 distortion**: `R_tri = 4 if M <= 8 else 2` gives `TriFP8` at `M=1` at most `4 * 3 MiB * 4 = 48 MiB < 96 MiB L2` (**100% warm L2**), while `fso_v2` uses `R_fso = 16` (`~198 MiB`, cold L2) — this actually *penalizes* `fso_v2` at `M=1`, but invalidates apples-to-apples Cold-L2 comparison.
   - **Zero correctness verification**: None of `bench_isolated_vs_community.py`, `bench_isolated_part2.py`, or `bench_comm_moe.py` verifies kernel outputs against any reference.

### 4.2 E2E Benchmark, Logit Parity & `fso_sglang_patch.py`

4. **Finding B-4 (`confirmed`, Low/Medium — `fso_sglang_hook/fso_sglang_patch.py:254-300`, `bench_e2e_q35.py:39`)**:
   - **Missing `max_tokens` guard (`fso_sglang_patch.py:254-273, 198-222`)**: `_fso_prepare_mlp` and `_fso_moe_forward` invoke `fso.comm.all_reduce` / `fso.comm.moe_combine_reduce` without checking `hidden_states.shape[0] <= comm.max_tokens` (`8192`), unlike `_fso_tp_all_reduce` (`:342`). Prefill chunks `> 8192` tokens will fail or OOB.
   - **Hidden-state capture skipped (`fso_sglang_patch.py:286, 293`)**: Setting `_fso_skip_prepare_attn = True` on layers `1..39` skips `prepare_attn_and_capture_last_layer_outputs`, silently dropping `captured_last_layer_outputs` if speculative decoding / EAGLE hidden capture is enabled.
   - **Verified sound**: `shared_expert` in sglang's `Qwen2MoeSparseMoeBlock` (`qwen2_moe.py:365-372`) sets `reduce_results=False` (TP-sharded), so `_fso_bias_after_reduce = False` (`fso_sglang_patch.py:151-155`) is mathematically exact and does not double-count. Qwen3.5 `config.json` confirms `num_experts=256`, `num_experts_per_tok=8`, `norm_topk_prob=true`, `shared_expert_gate=true`, `layernorm_zero_centered_gamma=true`.
   - **Config & E2E parity audit**:
     - `bench_e2e_q35.py:39` sets `mamba_ssm_dtype="bfloat16"` (overriding `config.json`'s `"float32"`), applied identically to both community and FSO (fair apples-to-apples, should be disclosed in reports).
     - `fso_sglang_patch.py:86, 130` requantizes the 128×128 block-FP8 checkpoint to 1×32 MXFP8 at load time, explaining `fso_v3` vs `comm_v3` first-token logits (`min_cos = 0.995265`, `rel_l2 = 0.0843`, `top1 = 7/8`).
     - Comparing pre-opt vs post-opt E2E logits (`logits_fso_opt_v3.pt` vs `logits_fso_v3.pt`): **rows 1–7 are `0.00000` bit-identical**; row 0 has `max_abs = 1.67188, cos = 0.998721, top1 = True` (matching baseline run-to-run variance: `logits_comm_v2.pt` vs `logits_comm_v3.pt` has `max_abs = 1.6875, rel_l2 = 0.038`).
     - Live Nsight Systems SQLite (`nsys_fso_dec_b32.sqlite` vs `nsys_fso_opt_dec_b32.sqlite`, 10 B=32 decode steps across 2 ranks):
       - `moe_topk_from_logits_u16`: `4.167 ms` (`5.21 us/call`) -> `2.041 ms` (`2.55 us/call`, **2.04× faster**).
       - `dense_smallm` (`M=32`): `15.893 ms` (`bf16x`) + `4.039 ms` (`prequant`) + `2.354 ms` (`quantize_1x32_packed`) = `22.286 ms` -> `15.029 ms` (`2400x bf16x_m16_rt1` @ `6.26 us/call`, **1.48× faster**).
       - No silent fallback occurred; B=32 wall-clock in `e2e_fso_opt.json` (`6.741 -> 6.740 ms`) stays flat because `shared_expert` overlaps behind `90 us/layer` routed MoE on `alt_stream`, while `B=1/8/16` improve by `+5.6% / +3.2% / +3.9%`.

---

## 5. Concrete Recommended Fixes (Awaiting User Confirmation — Not Applied)

1. **Fix K-1 (`python/fish_scales_ops/_ops/moe/__init__.py:121`)**:
   Change `if logits.stride(1) != 1:` to `if logits.numel() > 0 and logits.shape[1] > 1 and logits.stride(1) != 1:`.
2. **Fix K-2 (`kernels/sm120/moe_glue.py:455-509, 946-1034`)**:
   - Track a boolean/bitmask of already-selected indices (or use `val >= bv` when `be == 0x7FFFFFFF`, i.e., treat any finite/`-inf` candidate as better than "none selected yet", and mark selected indices as excluded via a per-lane 8-bit `used_mask` instead of overwriting with `-inf`!) so `-inf` logits select their real lowest expert index `0..E-1` instead of `0x7FFFFFFF`.
   - For `NaN`, either detect `val != val` during load/max scan and propagate `NaN` into `topk_w` (matching `F.softmax`) or explicitly document and test the NaN-handling contract across both `reg256` and SMEM paths.
3. **Fix K-3 (`python/fish_scales_ops/_ops/dense/base.py:177-197, 295-315`)**:
   Unify `_smallm_config` and `mxfp8_dense_smallm_route_sm120` with `_launch_smallm_*`: remove the stale `rt=2` path for `9 <= M <= 16` (`m16_rt2` no longer exists), return `nc=2, rt=1, smem=44544` for `m16_rt1` and `smem=89088` for `m64_sm120`, and account for `grid_y = (M + 15) // 16` (or `1 if M <= 32 else 2`) in the grid calculation. Remove unreachable `nbc == 4` branch in `dense_smallm.py:309-312`.
4. **Harden K-4 (`kernels/sm120/moe_glue.py:108-200, 734`)**:
   Set `has_side_effects=True` on warp-collective `shfl.sync.*` inline-asm helpers (or add explicit `sync_warp()` before/after) so future LLVM/ptxas versions cannot sink `shfl.sync` into divergent branches; rename the factory inner kernel cleanly per specialization (`_moe_topk_u16_reg256_kernel` / `_moe_topk_f32_reg256_kernel`) for readable Nsight traces.
5. **Harden Verifier (`tests/test_sm120_q35_opt_verification.py`)**:
   Apply all 6 KDA defense tightenings listed in Section 3 (fresh salted seed, full legal input + rejection + canary + route-query suite, all-input CUDA Graph mutation vs FP64, asserted extreme/NaN/`-inf`/SMEM-poison probes, strict elementwise `worst_ratio` + `bf16x==prequant` bit-parity, and zero-FSO pure-PyTorch FP64 Activation Contract v1 reference on heavy-tailed outlier inputs).
6. **Harden Benchmarks & Hook (`5090:~/fso_5090_q35/*`)**:
   Fix `sgl_per_token_quant_fp8` 3-arg call, raise `max_r=384` for `shared_down` Cold-L2 parity, size `R_tri` for `>= 288 MiB` cold L2 and match exact local routing pairs without replacement in `bench_comm_moe.py`, add post-timing correctness checks, and add `shape[0] <= comm.max_tokens` + `captured_last_layer_outputs is None` guards in `fso_sglang_patch.py`.

---

*Audit complete. No candidate kernels, ops, manifests, tests, benchmarks, or hooks were modified.*


---

## 6. Closure Verification Addendum — Commit `6742a2e8` (Independent Read-Only Re-Audit)

- **Audited Commit**: `6742a2e8e735323e681af6c0c2d891d0c9dbda0f` (`feat/sm120-qwen35a3b-opt`, local, NOT pushed)
- **Hardware Probed**: RTX 5090 (`sm_120a`), isolated idle GPU 2 under `flock` + `~/bin/gpulock` (GPU 0 untouched)
- **Closure Verdict**: **`PASS — 0 confirmed / 0 suspect remaining`**
  - Anti-Cheat Verdict: **PASS** (zero cheats, zero shortcuts, zero tolerance loosening)
  - Kernel & Dispatch Findings (`K-1..K-4`): **4/4 CLOSED**
  - Verifier 6-Defense Gaps (`V-1..V-6`): **6/6 CLOSED** (`67 passed, 0 skipped` under fresh seed `FSO_AUDIT_SEED=135792468`)
  - Benchmark & Hook Findings (`B-1..B-4`): **4/4 CLOSED**
  - 4-Tool `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`): **0 errors / 0 hazards / 0 warnings**

### 6.1 Post-Fix Source & Binary SHA-256 Parity (Commit `6742a2e8`)

All 11 files touched by commit `6742a2e8` match **bit-for-bit (SHA-256)** between local `/Users/aniya/agy_fso/fso_v2_5090` and `5090:~/fso_v2_5090` (and deleted `tests/test_sm120_q35_opt_verification.py` is confirmed absent remotely):

| File | Local & Remote SHA-256 | Match |
|---|---|---|
| `build/manifest_dense.py` | `9c3f6827f9593303c9dd9b3230362d6e14fbab303242c21901adb4d849eb9ae0` | EXACT |
| `build/manifest_moe.py` | `b895418dcac83142cbf5819812252bb284a81aba9c247f35128cd5143e5df754` | EXACT |
| `kernels/sm120/dense_smallm.py` | `3d63004cb3223570e82f3e8320cb9b8286d1cda7ee131fbef5947bb7aefe3da2` | EXACT |
| `kernels/sm120/moe_glue.py` | `b2c9fb075773bdade185fe5c175a2968ada36e2e371eefaa9ccb5dbc07faf0c6` | EXACT |
| `python/fish_scales_ops/_ops/dense/base.py` | `196f567b18bca58db94a08ee1958d1b5aa9a4163ca7f3c5fc9993b655a4e9d76` | EXACT |
| `python/fish_scales_ops/_ops/dense/sm120.py` | `61e414136eac1c92e60d473875d0acdbf21363d4030293ce03708b963ce52d72` | EXACT |
| `python/fish_scales_ops/_ops/moe/__init__.py` | `8099aa7108240d761200491889b249daa403e5f67ab4a1db632b8f5a35917b71` | EXACT |
| `python/fish_scales_ops/_ops/moe/sm120.py` | `333772bae0d1432dbd69d3209a708e3f86bc8233449e4d01046b8794aaae9f56` | EXACT |
| `tests/gpu/test_sm120_q35_opt_verification.py` | `b19c1bef1a78614870204b758520cbf434f4baa8710e748cd407ea12daba7278` | EXACT |
| `README.md` | `9b7423d519491150f1ae0995ce9cbbb80bfc7991fb81e01a97ce18ec7c9a09cd` | EXACT |
| `README_zh.md` | `c348a9958ffc71eb96f05296752c157adbf8e1f297b45dcc1a2b86496d301ea4` | EXACT |

- **Rebuilt library freshness**: `5090:~/fso_v2_5090/python/fish_scales_ops/_lib/libfso_kernels_sm120a.so` (`2026-12-04 19:35:52 UTC`) is strictly newer than every source file (`moe_glue.py` `19:34:58`, `dense_smallm.py` `19:27:57`).
- **Rebuilt cubin resource usage (`cuobjdump -res-usage`)**:
  - `moe_topk_from_logits_{u16,f32}_reg256_sm120.cubin`: `REG:38, STACK:0, SHARED:0, LOCAL:0` (distinct kernel symbols `kernel_cutlass__moe_topk_from_logits_{u16,f32}_reg256_kernel_...`).
  - `moe_topk_from_logits_u16_sm120.cubin` (legacy SMEM): `REG:38, STACK:0, SHARED:1024, LOCAL:0`.
  - `dense_smallm_{bf16x,prequant}_m16_rt1_sm120.cubin`: `REG:128, STACK:0, SHARED:1024, LOCAL:0` (dynamic SMEM `44544 B`, exact 2 CTAs/SM budget).

### 6.2 Per-Item Closure Status (`K-1..K-4`, `V-1..V-6`, `B-1..B-4`)

| ID | Status | Concrete Closure Verification Evidence |
|---|---|---|
| **K-1** | **CLOSED** | `_ops/moe/__init__.py:121` guards `if logits.numel() > 0 and logits.shape[1] > 1 and logits.stride(1) != 1:`. Live probe passed 48/48 `M=0` combinations (`E in {1,8,256,320}` × `bf16/fp16/fp32` × `renormalize=True/False` × `with_shared_gate=True/False`). |
| **K-2** | **CLOSED** | `kernels/sm120/moe_glue.py:203-256, 543-582, 1044-1134` implements exact IEEE-754 order-preserving radix keys `_f32_to_ord_i32` / `_ord_i32_to_f32` (`INT32_MIN < -inf < finite < -0.0 == +0.0 < +finite < +inf < canonical qNaN 0x7FC00000`) on **both** `reg256` (`E <= 256`) and legacy SMEM (`E > 256`). Live adversarial torture passed 100% (see Section 6.3). |
| **K-3** | **CLOSED** | `_ops/dense/base.py:172-209, 293-303` and `_ops/dense/sm120.py` unify host queries and runtime dispatch on single-source-of-truth `_plan_smallm_launch` (`SmallMLaunchPlan`). Sweep over **1,408** boundary shapes (`M in [1..65] × N in [128..6144] × K in [128..5120]`) confirmed 0 mismatches, zero stale `rt=2` for `M > 8`, exact `grid = grid_x * grid_y`, and exact `smem` (`(16,2048,256)->m16_rt1/44544/128`, `(64,2048,256)->m16_rt1/44544/grid_x=64,grid_y=4,grid=256`, `(16,4608,2048)->m64/89088/144`). |
| **K-4** | **CLOSED** | All 5 warp-collective `shfl.sync.*` inline-asm helpers (`moe_glue.py:108-199`) now set `has_side_effects=True`; inner `@cute.kernel` functions renamed to `_moe_topk_from_logits_{u16,f32}_reg256_kernel` (`moe_glue.py:1162-1208`); unreachable `nbc == 4` branch in `_stage_x_bf16` `total_blks >= 256` removed (`dense_smallm.py:294-303`); `cuobjdump -sass` confirms all `SHFL.BFLY` / `SHFL.IDX` instructions are warp-uniform (`PT`). |
| **V-1** | **CLOSED** | `tests/gpu/test_sm120_q35_opt_verification.py:41-45, 955-999` adds `FSO_AUDIT_SEED`-salted generators + randomized holdout shapes & distributions (uniform + heavy-tailed Student-t ratio) for both Dense and MoE. Fresh-seed run (`FSO_AUDIT_SEED=135792468`) passed `67/67`. |
| **V-2** | **CLOSED** | Moved to `tests/gpu/`; covers `M=0/E=1` (K-1), `M=65536` grid-stride, `topk < 8`, aligned/unaligned stride traps, `vec_ok=1` + `with_shared_gate=True`, chunked K (`FSO_SMALLM_ROUTE=on`), direct AOT canary guard bands (`0xDEAD` + `0x7FC0`), illegal-input `pytest.raises`, and K-3 host-query consistency. |
| **V-3** | **CLOSED** | Explicit-stream CUDA Graph capture & multi-round replay mutating **all** inputs in-place (`x`/`xq`/`sx`/`dw.weight`/`dw.scale`/`bias`/`residual` for Dense with full epilogue; `logits`/`n_valid`/`expert_map` across `bf16`/`fp16`/`fp32`, `reg256` + `E=320` SMEM for MoE), validated strictly against zero-FSO FP64 references (zero self-comparison). |
| **V-4** | **CLOSED** | Asserts explicit K-2 contracts on `-0.0/+0.0`, 7-finite + `-inf`, all `-inf`, single/all `NaN`, `+Inf`, near-FTZ, subnormals, `shared_gate` extremes on **both** `E=256` and `E=320`; Dense adds 0-ULP power-of-2 one-hot, subnormals, `3.39e38`, `±Inf`, sparse-NaN row isolation (`rows 1..M-1` verified clean), UE8M0 scales `{0,1,127,254,255}`, bias `+0.0` bit-identity, and SMEM poisoning on `M=17`/`M=1`. |
| **V-5** | **CLOSED** | **Zero tolerance loosening**: Dense tightened from `rel_l2 < 5e-3` to `_assert_dense_strict` (`isfinite` + `global_rel <= 3e-3` + `max_row_rel <= max(5e-3, 2*tol)` + KDA elementwise `worst_ratio <= 1.0` at `0.015` relative/RMS floor) + bit-exact `bf16x == prequant` (`uint16`); MoE asserts `gate.numel() == 0` when `with_shared_gate=False` and `max_abs < 1e-5` on weights & gate. |
| **V-6** | **CLOSED** | Replaces FSO-dependent reference with zero-FSO pure-PyTorch Activation Contract v1 FP64 reference (`:52-145`), tests `40×` outlier-channel heavy-tailed activations (`:310-337`), and adds 1000-call zero-leak check covering both PyTorch allocator and driver `torch.cuda.mem_get_info` (`:1001-1032`). |
| **B-1** | **CLOSED** | Fixed 3-arg `sgl_kernel.sgl_per_token_quant_fp8(x, xq, sx)` across `bench_isolated_vs_community.py:132`, `bench_isolated_part2.py:97`, and new `bench_isolated_clean_coldl2.py:215`. |
| **B-2** | **CLOSED** | Raised `max_r=512` (`target_mib=300`) in `bench_isolated_vs_community.py:118` and `bench_isolated_part2.py:84`; `bench_isolated_clean_coldl2.py:182-187` sizes independent per-dtype rings (`R_f/R_b/R_p`) with explicit `assert R * w_bytes >= 300 MiB` (covering `shared_down`), includes activation+output bytes in MBU, and checks pre/post correctness. |
| **B-3** | **CLOSED** | `bench_comm_moe.py` uses identical without-replacement `torch.argsort` local routing for `fso_v2`, `TriBF16`, and `TriFP8`, verifies pre/post FP64 correctness (`rel < 0.08/0.02/0.12`), and scales rings symmetrically for Cold-L2. *(Minor observation: at `M=8, 16`, modulo rotation on random base IDs causes minor copy-0 expert reuse, yielding `246 MiB` and `249 MiB` actual distinct touched FP8 weights vs `324/318 MiB` nominal — still `2.56–2.59×` the 96 MiB L2 and 100% symmetric across all 3 candidates; `M=1, 32, 64` hit `300, 480, 654 MiB` actual distinct.)* |
| **B-4** | **CLOSED** | `fso_sglang_hook/fso_sglang_patch.py` adds `<= comm.max_tokens` guards in `_fso_moe_forward` (`:201`) and `_fso_prepare_mlp` (`:269`), and preserves `captured_last_layer_outputs` on layers `1..39` via `elif captured is not None:` (`:309-321`) with mutable-residual clone protection. Re-verified post-KDA E2E JSON (`e2e_fso_opt_postkda.json`: `B=1: 2.11ms, B=16: 5.03ms, B=32: 6.73ms`). |

### 6.3 Adversarial `_f32_to_ord_i32` Radix-Key Probe Results

Executed live on RTX 5090 GPU 2 across `E in {1, 2, 7, 8, 16, 255, 256 (vec_ok=1 & col_off=1 vec_ok=0), 257, 320}` × `renormalize in (True, False)` × `fp32/bf16/fp16`:
- **Total-order & subnormal stress**: Verified exact strict ordering `-inf < -FLT_MAX < -FLT_MIN < -max_sub < -min_sub (0x80000001) < -0.0 == +0.0 < +min_sub (0x00000001) < +max_sub < +FLT_MIN < +FLT_MAX < +inf < NaN`, plus raw `uint16` BF16 (`0x0001/0x8001/0xFFC1/0x7F81`) and FP16 (`0x0001/0x8001/0xFE01/0x7C01`) subnormals and NaNs. **0 failures.**
- **All 6 IEEE-754 FP32 NaN bit classes**: `+qNaN (0x7FC00000)`, `+sNaN (0x7F800001)`, `+maxNaN (0x7FFFFFFF)`, `-qNaN (0xFFC00000)`, `-sNaN (0xFF800001)`, `-maxNaN (0xFFFFFFFF)` — single NaN, `-sNaN` vs `+inf` (NaN wins), multiple mixed NaN payloads (lowest-index tie-breaking), all `-sNaN`, all `-qNaN`: **0 failures**, `0 <= id < E`, `wts` 100% `NaN`.
- **Exact `reg256` vs legacy SMEM parity (`E=256`, direct AOT launch)**: Bit-identical `topk_ids` and `NaN` masks, finite weight diff `<= 1e-6` across all 20 extreme rows (`renormalize=0, 1`).
- **`expert_map` + `n_valid={0,2}` + `with_shared_gate=True` (12 extreme gate logits incl. `±inf`, `-qNaN`, `+sNaN`) + `M=65536` grid-stride (`E=256, 320`)**: **0 failures.**
- **Fresh-seed verifier**: `FSO_AUDIT_SEED=135792468 python3 -m pytest -q -rs tests/gpu/test_sm120_q35_opt_verification.py` -> **`67 passed in 3.68s`** (0 skipped, 0 failed).

### 6.4 4-Tool `compute-sanitizer` & `ncu` Availability Verification

Targeted GPU probe exercising rebuilt `moe_topk` (`reg256` `bf16` aligned+`sg`+`emap`+`n_valid`, `bf16` unaligned, `fp16`, `fp32` with `-inf`/`NaN`/`-0.0`, odd `E=17`, and legacy SMEM `E=320` `bf16`/`fp32`) and `dense_smallm` (`m8_rt2`, `m8_rt1`, `m16_rt1` `grid_y=1/2/4` partial `M=9/17/63` & `nbc=4/8/16`, `m64` resident, and chunked `K=2176/2304`, both `bf16x` and `prequant`, with `bias+residual+gelu_erf`):

| Sanitizer Tool (`CUDA 13.0`) | Observed Summary | Result |
|---|---|---|
| `compute-sanitizer --tool memcheck` | `ERROR SUMMARY: 0 errors` | **PASS** |
| `compute-sanitizer --tool racecheck` | `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)` | **PASS** |
| `compute-sanitizer --tool initcheck` | `ERROR SUMMARY: 0 errors` | **PASS** |
| `compute-sanitizer --tool synccheck` | `ERROR SUMMARY: 0 errors` | **PASS** |

- **`ncu` (Nsight Compute) Unavailability Note**: Independently verified on `5090` that Nsight Compute hardware-counter profiling is unavailable in this environment for two independent reasons:
  1. `/home/aniya/issue6/rootfs/usr/local/cuda-13.0/bin/ncu --version` exits with: `ERROR : nsight-compute directory is not found under /home/aniya/issue6/rootfs/usr/local/cuda-13.0/bin/../ or /opt/nvidia. Nsight Compute is not installed on your system.`
  2. `/proc/driver/nvidia/params` enforces `RmProfilingAdminOnly: 1` (restricting GPU hardware performance counters to root/CAP_SYS_ADMIN).
  - Accordingly, kernel-level verification on 5090 relies on `cuobjdump -res-usage`/`-sass`, all 4 `compute-sanitizer` tools, Nsight Systems (`nsys`) kernel traces, and symmetric `>= 300 MiB` Cold-L2 + 512 MiB Cold-Copy-Floor MBU telemetry.

*Closure re-audit complete. Strictly read-only on all candidate code, ops, manifests, tests, benchmarks, and hooks (`git status` shows only `docs/hack-audit-sm120-5090.md`).*
