# KDA Adversarial Hack & Bug Audit — SM100/SM103 GDN Decode & Conv1D

- **Auditor**: Independent Adversarial KDA Auditor (did not author candidate kernels, ops, manifests, or tests)
- **Target Repo & Commit**: `/Users/aniya/agy_fso/fso_v2`, branch `feat/sm100-gdn-decode`, commit `38f8181` (verified SHA-256 identical on `b300:~/fso_v2_b300`)
- **Hardware Probed**: NVIDIA B300 SXM6 AC (`sm_103a`, 126 MiB L2, 8.0 TB/s spec HBM, 6.34 TB/s same-session copy floor), CUDA 13.0, PyTorch `2.13.0+cu130`, CuTe-DSL `4.8.0`, sglang Triton baseline
- **Reference Baseline Studied**: `NVlabs/kda` (`origin/260927-kda-for-kda` & `origin/pages`, read-only via `git -C ~/refs/kda show`)
- **Audit Mode**: Strictly **read-only** on all kernels, ops, manifests, and tests. No code or test files were modified.

---

## Executive Summary

**Anti-Cheat Verdict (Intentional Reward Hacking)**: **CLEAN** — No distribution-fitted constants, shape-keyed numerical shortcuts, history/channel dropping, or threshold-gaming hacks were found in any of the 7 SM100 GDN kernels. On standard and OOD inputs, FSO's FP32 internal math is actually **30×–1000× closer to pure FP64** (`rel_l2 = 0.0 .. 1.2e-4`) than `sglang`'s Triton baseline (`rel_l2 = 3.2e-3 .. 3.6e-3`).

**Real Bugs & Benchmark Integrity Verdict**: **MULTIPLE CONFIRMED CRITICAL BUGS & BENCHMARK DISTORTIONS** — Static analysis + live B300 adversarial probing confirmed:
1. **4 Fatal GPU Device Crashes (`CUDA_ERROR_MISALIGNED_ADDRESS`, error 716)** in `sm100_gdn_conv1d_update` on legal `conv_bias` slices and `D >= 256, D % 8 != 0` with `B >= 2` (even on all-padding rows!).
2. **6 TVM-FFI Launch Rejections (`ValueError: Misaligned Tensor data`)** on legal contiguous 2B/8B-aligned BF16 slices due to over-strict `assumed_align=16` / `4` declarations in `build/manifest_sm100.py`.
3. **Silent State Corruption & Garbage Output in `gdn.decode_step(..., pad_slot_id >= 0)`** (e.g., `pad_slot_id=0` in sglang's MambaPool): `conv1d_update` respects `pad_slot_id`, but `decode` has no `pad_slot_id` parameter, mutating `ssm_states[0]` (`max_diff = 0.701`) and writing non-zero garbage (`max_abs = 2.625`).
4. **3 Validation Bypasses in `GdnSM100.decode` causing OOB Global Memory Reads / Silent Wrong-Shape Reshaping**: negative `a_col_off`/`b_col_off`/`z_col_off`, non-zero `z_col_off` on 3D `z`, and wrong-shape 3D `z` with matching total numel.
5. **CUDA `grid.y > 65535` Launch Failure (`CUDA Error Code: 1`)** in `gdn.decode` at `B = 2048, HV = 32` (`B * HV = 65536`).
6. **3D Non-Contiguous `conv_state` Descriptor Truncation** in `_flat_u16_storage` (truncates view length by `2 * D` elements on last slot).
7. **Non-Atomic Mutation in `gdn.decode_step`**: invalid `decode` arguments leave `conv_state` mutated before raising `ValueError`.
8. **Finite-Input `Inf * 0.0 = NaN` Explosion** in `gdn.decode` when `A_log >= 89.0` and `a + dt_bias = -100.0`, plus a **>30,000× softplus relative-error cliff** across `x = -10.0` from `lg2.approx.f32(1 + exp(x))` cancellation at large `A_log`.
9. **Severe Benchmark Distortion in `runs/bench_gdn_sm100.py`**: Idle-GPU eager `torch.cuda.Event` timing confounds ~24–45 µs CPU launch latency with ~6–12 µs GPU kernels (fabricating fake **1.20×–1.39×** speedups at FP32 `B=1, 4, 8` where true Cold-L2 CUDA Graph FSO is actually **0.74×–0.90× slower than Triton**, while masking real **1.07×–1.25×** wins at `B=64, 128`), AND `n_rot = min(16, ...)` violates its claimed `>= 384 MiB (3× L2)` Cold-L2 guarantee at `B=1, 4, 8` (16–128 MiB warm L2).

---

## Baseline Sanity & Cubin Resource Audit (B300)

- **Existing suite (`pytest -q tests/gpu/test_gdn_sm100.py`)**: `60 passed in 5.04s` (none of the 9 confirmed bugs above are caught by the existing suite).
- **Cubin Resource Usage (`cuobjdump -res-usage build_artifacts/sm_100f/sm100_gdn_*.cubin`)**:
  - All 7 kernels have `STACK:0 LOCAL:0` (zero register spills):
    - `sm100_gdn_decode_fp32_plain`: `REG:34`, `sm100_gdn_decode_fp32_rmsnorm`: `REG:34`, `sm100_gdn_decode_fp32_rmsnorm_c4`: `REG:42`
    - `sm100_gdn_decode_bf16_plain`: `REG:55`, `sm100_gdn_decode_bf16_rmsnorm`: `REG:64`, `sm100_gdn_decode_bf16_rmsnorm_c4`: `REG:62`
    - `sm100_gdn_conv1d_update`: `REG:54`
- **Direct Parity vs `sglang` Triton + Pure FP64 (Drama 3 `H=16, HV=32, K=128, V=128`, `B in {1, 2, 8, 16}`)**:
  - `FP32`: FSO vs FP64 `rel_l2 = 1.3e-6 .. 1.2e-4` | Triton vs FP64 `rel_l2 = 3.3e-3 .. 3.6e-3` | `conv_state` bit-identical to Triton.
  - `BF16`: FSO vs FP64 `rel_l2 = 0.0 .. 8.2e-5` | Triton vs FP64 `rel_l2 = 3.2e-3 .. 3.5e-3` | `conv_state` bit-identical to Triton.

---

## Part 1: Candidate Kernel & Op Audit (KDA Checklist A–H)

Scope:
- `kernels/sm100/gdn.py` (all 7 AOT kernels: `sm100_gdn_decode_{fp32,bf16}_{plain,rmsnorm,rmsnorm_c4}` + `sm100_gdn_conv1d_update`)
- `build/manifest_sm100.py` (`SM100_GDN_SPECS`, `_sm100_gdn_decode_args`, `_sm100_gdn_conv1d_args`)
- `python/fish_scales_ops/_ops/gdn/{__init__,base,sm100}.py` and `python/fish_scales_ops/gdn/__init__.py`

### Summary Matrix (Checklist A–H)

| Check | Kernel Family / Scope | Verdict | Summary |
|---|---|---|---|
| **A** Distribution constants | All 7 kernels | **clean** | All constants (`_LN2`, `_LOG2E_{HI,LO}`, `0x101f`, `20.0`, `-10.0`, `1e-6`, `1/128`) are mathematically derived; OOD one-hot / `q*4,v*8` / `scale<=0` probes match FP64 (`rel_l2 = 0.0` out, `<=5.8e-8` state). |
| **B** Shape / layout / alignment | `sm100_gdn_conv1d_update`, `sm100_gdn_decode_*`, `sm100.py`, `manifest_sm100.py` | **confirmed** | **4 fatal `CUDA_ERROR_MISALIGNED_ADDRESS` crashes**, **6 TVM-FFI alignment rejections** on legal BF16 slices, **3 validation bypasses (OOB reads / wrong-shape 3D `z`)**, **`grid.y > 65535` launch failure**, **3D `conv_state` span truncation**, and **non-atomic `decode_step` mutation**. |
| **C** State / history truncation | `gdn.decode_step` (`__init__.py`), all 7 kernels | **confirmed** | `decode_step(..., pad_slot_id=0)` corrupts `ssm_states[0]` (`max_diff=0.701`) and outputs garbage (`max_abs=2.625`) because `decode` lacks `pad_slot_id`. Core recurrence, 4-CTA DSMEM, 64-bit >5.2 GiB state offsets, and 48 route/GQA combos are clean. |
| **D** Extreme numerical values | All 6 `sm100_gdn_decode_*` | **confirmed** | Finite `A_log >= 89.0` + `a + dt_bias = -100.0` triggers `+Inf * 0.0 = NaN` in `out` & `ssm_states` while FP64 is finite. Also `q=1e20` (valid BF16) overflows FP32 `q*q` to `+Inf` -> zeroed output (`suspect`/standard FP32 norm). |
| **E** Low-precision intermediates | All 6 `sm100_gdn_decode_*` | **confirmed** | `_softplus_f32` uses `lg2.approx.f32(1 + exp(x))` for `x >= -10.0`, causing a **>30,000× relative-error cliff** at `x = -9.999` (`rel_err = 1.03e-3` at `A_log=10`, `5.09e-3` at `A_log=11, x=-9.5` vs `3.2e-8` at `x=-10.001`). All other intermediates are exact FP32. |
| **F** Caching & replay | All 7 kernels (incl. `*_c4`) | **clean** | CUDA Graph capture + replay with ALL 10 inputs mutated in-place (including `A_log`, `dt_bias`, `norm_w`, `conv_weight`, `conv_bias`, and flipping valid↔`-1` slots) passes on both `c4` (`B=1,2`) and `1cta` (`B=16`) (`max_rel_l2 <= 9.3e-5`). 1000-call zero-leak passes. |
| **G** Missing / unverified outputs | All 7 kernels | **clean** | Every output element overwritten (NaN-poisoned `out=` verified), untouched slots bit-exact, `conv_state` bitwise shift bit-exact on `0x8000`/`0xBF80`/`0xFF7F`/`0xC000`, `out==mixed_qkvz` & `out==z` aliases clean. (Verifier gaps in Part 2.) |
| **H** Suspicious comments | All files | **clean** | Zero threshold-gaming comments. Minor hygiene only: unused `_process_pair_f32_regs` (`gdn.py:538-560`), unused `row_step4` (`gdn.py:731`), unused `base.py:8-17`, stale BF16 `v2.u32` docstring (`gdn.py:7-17`). |

---

### Detailed Findings & Minimal Reproducers

#### [B1 — CONFIRMED / CRITICAL] `sm100_gdn_conv1d_update`: Fatal `CUDA_ERROR_MISALIGNED_ADDRESS` (716) for `D >= 256, D % 8 != 0, B >= 2` (Including All-Padding Rows)
- **Where**:
  - `kernels/sm100/gdn.py:1140, 1145-1147, 1158-1161, 1175-1178, 1221`
  - `python/fish_scales_ops/_ops/gdn/sm100.py:271, 297-298`
- **Root Cause**:
  - `full_tile = (c0 + 256) <= qkv_dim` is `True` for `tile_c = 0` whenever `D >= 256`, regardless of `D % 8`.
  - For `batch_i = 1`, `out_row_addr = out_base + 1 * D * 2`. When `D % 8 != 0` (e.g., `D = 257` -> `+514` bytes, `D = 258` -> `+516` bytes), `out_row_addr` is **NOT 16-byte aligned**, yet lines `1221` (valid slot) and `1161` (pad slot!) issue `st.global.v4.u32` (128-bit store requiring strict 16B alignment).
  - Additionally, `sm100.py:297-298` attempts to fix misaligned `mixed_qkvz` via `mixed_qkvz = mixed_qkvz[:, :D].contiguous()`, which gives `stride(0) = D = 257` — still not divisible by 8 — causing `ld.global.v4.u32` at line `1178` to crash as well.
  - Note: for unpadded contiguous `conv_state [slots, 257, 3]`, `sm100.py:271` rejects with `ValueError` (`771*2 % 16 != 0`); whenever `conv_state` has a 16B-aligned padded slot stride (e.g., `stride(0) = 776`, as in aligned cache pools), all Python guards pass and the GPU faults.
- **Minimal Reproducer & B300 Output**:
  ```python
  B, D = 2, 257
  mqz = torch.randn(B, 512, dtype=torch.bfloat16, device="cuda")
  cs = torch.randn(4 * 776, dtype=torch.bfloat16, device="cuda").as_strided((4, D, 3), (776, 3, 1))
  cw = torch.randn(D, 4, dtype=torch.bfloat16, device="cuda")
  idx = torch.tensor([0, 1], dtype=torch.int32, device="cuda")  # or [-1, -1] for pad crash!
  gdn.conv1d_update(mqz, cs, cw, idx, qkv_dim=D); torch.cuda.synchronize()
  ```
  Observed on B300 (probes `2a`, `2b`, `2k`):
  `rc=1: Returning 716 (CUDA_ERROR_MISALIGNED_ADDRESS) from cuCtxSynchronize_v2`

#### [B2 — CONFIRMED / CRITICAL] `sm100_gdn_conv1d_update`: Fatal `CUDA_ERROR_MISALIGNED_ADDRESS` (716) on Odd-Offset Contiguous `conv_bias`
- **Where**:
  - `kernels/sm100/gdn.py:1079-1081, 1197`
  - `python/fish_scales_ops/_ops/gdn/sm100.py:283`
  - `build/manifest_sm100.py:767`
- **Root Cause**:
  - `manifest_sm100.py:767` declares `conv_bias` with `align=2`, and `sm100.py:283` accepts any contiguous 1D BF16 tensor (`conv_bias.is_contiguous() == True`).
  - When `conv_bias = full_bias[1:]` (`data_ptr() % 4 == 2`), TVM-FFI allows launch and `_conv_pair_step` (line `1080`) executes `ld.global.nc.u32` (4-byte aligned instruction) on a 2-byte-aligned pointer!
- **Minimal Reproducer & B300 Output**:
  ```python
  cb = torch.randn(257, dtype=torch.bfloat16, device="cuda")[1:]  # contiguous, data_ptr % 4 == 2
  gdn.conv1d_update(mqz, cs, cw, idx, conv_bias=cb, qkv_dim=256); torch.cuda.synchronize()
  ```
  Observed on B300 (probe `2c`):
  `rc=1: Returning 716 (CUDA_ERROR_MISALIGNED_ADDRESS) from cuCtxSynchronize_v2`

#### [B3 — CONFIRMED / HIGH] Over-Strict TVM-FFI `assumed_align` Rejects Legal Contiguous BF16 Slices
- **Where**: `build/manifest_sm100.py:742, 743, 747, 748, 765, 766, 769` and `python/fish_scales_ops/_ops/gdn/sm100.py:161-180, 271, 290-302`
- **Root Cause**:
  - `_f1d(cute, dtype, align)` generates strict TVM-FFI runtime pointer-alignment assertions:
    - `gdn_decode`: `A_log`, `dt_bias`, `norm_w` declared `align=4` even when `dtype=bfloat16` (2-byte natural alignment, loaded via `_ldg_u16_addr`!). `out` declared `align=16` even though `gdn_decode` ONLY writes `out` via 2-byte `_stg_u16_addr`!
    - `gdn_conv1d_update`: `conv_state`, `conv_weight`, `out_qkv` declared `align=16`, even when `D < 256` (scalar tail path explicitly exempted from 16B check by `sm100.py:271`!) or when `conv_weight = full_w[1:]` (contiguous 2D slice at 8B alignment). Note also that the scalar tail path (`gdn.py:1247`) loads `conv_weight` via `_ldg_v2_u32_addr` (8B alignment required).
- **B300 Probe Evidence (`2d, 2e, 2f, 2g, 2h, 2i`)**:
  - `2d` (`conv_weight = randn(257, 4)[1:]`, 8B-aligned): `ValueError: Misaligned Tensor data on argument #2 ... expected data alignment=16 bytes`
  - `2e` (`D=128`, 2B-aligned `conv_weight`): `ValueError: Misaligned Tensor data on argument #2 ... expected data alignment=16 bytes`
  - `2f` (`D=128`, 2B-aligned `conv_state`): `ValueError: Misaligned Tensor data on argument #1 ... expected data alignment=16 bytes`
  - `2g` (`D=256`, 2B-aligned `conv1d` `out`): `ValueError: Misaligned Tensor data on argument #5 ... expected data alignment=16 bytes`
  - `2h` (`gdn.decode`, 2B-aligned `out`): `ValueError: Misaligned Tensor data on argument #9 ... expected data alignment=16 bytes`
  - `2i` (`gdn.decode`, 2B-aligned bf16 `A_log`/`dt_bias`/`norm_w`): `ValueError: Misaligned Tensor data on argument #3 ... expected data alignment=4 bytes`

#### [B4 — CONFIRMED / HIGH] `gdn.decode` CUDA Launch Failure When `B * HV > 65535`
- **Where**: `kernels/sm100/gdn.py:1002, 1015, 1032` (and `1293` for `conv1d_update` if `B > 65535`)
- **Root Cause**: `gy = B * HV` is placed in `grid.y` (`grid=[gx, gy, 1]`), whose hardware limit is `65535`. For Drama 3 / Qwen3.5 (`HV = 32`), any `B >= 2048` (e.g., large-batch decode / speculative verify) has `gy >= 65536` and fails launch.
- **B300 Probe Evidence (`4b`, `B=2048, H=16, HV=32`)**:
  `4b grid.y=65536 (B=2048, HV=32): FAILED RuntimeError: CUDA Error Code: 1`

#### [B5 — CONFIRMED / HIGH] Validation Bypasses in `GdnSM100.decode` (OOB Reads & Silent Wrong-Shape 3D `z`)
- **Where**: `python/fish_scales_ops/_ops/gdn/sm100.py:100, 133-139, 225`
- **Root Cause**:
  1. `int(a.shape[1]) < a_col_off + HV` (line `100`) and `int(z.shape[1]) < z_col_off + HV * V` (line `138`) do not check `a_col_off >= 0`, `b_col_off >= 0`, `z_col_off >= 0` -> negative offsets pass and read before `data_ptr()`.
  2. For 3D `z` (`sm100.py:133-136`), `z_col_off != 0` is never rejected and line `225` passes `int(z_col_off)` into the kernel -> OOB read past `z`.
  3. Line `134` checks `if tuple(z.shape) != (B, HV, V) or int(z.stride(1)) != V: z = z.contiguous()` then `z_2d = z.view(B, HV * V)`. Any wrong-shaped 3D `z` with equal total elements (e.g., `(4, 4, 128)` for `B=2, HV=8, V=128`) is silently reshaped instead of raising `ValueError`!
- **B300 Probe Evidence (`3c/3d/3e`)**: All 5 illegal inputs (`a_col_off=-1`, `b_col_off=-1`, `z_col_off=-1`, `3D z` with `z_col_off=128`, and `3D z` shaped `(4, 4, 128)` for `B=2, HV=8`) were **ACCEPTED WITHOUT ERROR**.

#### [B6 — CONFIRMED / MEDIUM] `_flat_u16_storage` Truncates 3D Non-Contiguous `conv_state` Span (+ `STATE_LEN > 3` Unsupported)
- **Where**: `python/fish_scales_ops/_ops/gdn/sm100.py:31-34, 263, 309`
- **Root Cause**: `_flat_u16_storage(conv_state)` computes `rows, cols = t.shape[0], t.shape[1]; span = (rows - 1) * s0 + cols`, ignoring `t.shape[2] == 3`. On non-contiguous 3D `conv_state` (e.g. `big_conv[1::2]` or `big_conv[:, :D, :]`), the TVM-FFI 1D tensor view is **`2 * D` elements shorter** than the addresses read/written by the kernel for the last slot (observed in probe `3b`: `flat_len=22016 vs needed=23040`, short by `1024`; `D=384`: short by `768`). While raw pointer arithmetic currently stays inside PyTorch's backing allocation, any bounds-checked runtime/sanitizer or 1D non-contiguous call will fail. Separately, `sm100.py:263` rejects `STATE_LEN > 3` (whereas sglang's `triton_gdn_fused_proj.py:60-61` explicitly handles wider `conv_state` buffers with `STATE_LEN >= KERNEL_WIDTH - 1`).

#### [B7 — CONFIRMED / MEDIUM] `gdn.decode_step` Non-Atomic State Mutation on Validation Error
- **Where**: `python/fish_scales_ops/gdn/__init__.py:126-153`
- **Root Cause**: `decode_step` runs `conv1d_update(...)` (mutating `conv_state` in-place) before calling `decode(...)`, where `mixed_ba`, `ssm_states`, `norm_weight`, etc. are validated.
- **B300 Probe Evidence (`3i`)**: Passing `mixed_ba[:, :HV]` raised `ValueError`, yet `torch.equal(conv_state, orig)` was **`False`** (`conv_state` already mutated).

#### [C1 — CONFIRMED / CRITICAL] `gdn.decode_step(..., pad_slot_id >= 0)` Silently Corrupts `ssm_states[pad_slot_id]` & Outputs Garbage
- **Where**: `python/fish_scales_ops/gdn/__init__.py:112, 134, 136-153` and `kernels/sm100/gdn.py:660`
- **Root Cause**: `decode_step` exposes `pad_slot_id: int = -1` and passes it to `conv1d_update`, which skips `conv_state[pad_slot_id]` and copies raw `x` into `mixed_qkv`. However, `gdn.decode` has **no `pad_slot_id` parameter** and hardcodes `slot < 0 or slot >= num_slots` (`gdn.py:660`). Whenever a caller uses a non-negative pad slot (such as `pad_slot_id = 0` in sglang's MambaPool), `conv1d_update` and `decode` disagree: `decode` treats `slot == 0` as active, updates `ssm_states[0]` with un-convolved `x`, and writes non-zero garbage to `out`.
- **Minimal Reproducer & B300 Output (probe `3h`)**:
  ```python
  idx_pad0 = torch.tensor([0, 2, 5, 0], dtype=torch.int32, device="cuda")
  y = gdn.decode_step(mqz, mba, cs_c, cw, A_log, dt_bias, ss_c, idx_pad0, K**-0.5, norm_weight=nw, pad_slot_id=0)
  ```
  Observed: `conv_state[0] untouched=True, ssm_states[0] untouched=False, ssm_states[0] max_diff=7.010e-01, out[0] max_abs=2.625e+00`

#### [D1 — CONFIRMED / HIGH] `Inf * 0.0 = NaN` State & Output Poisoning on Finite `A_log >= 89.0`, `a + dt_bias = -100.0`
- **Where**: `kernels/sm100/gdn.py:495-504, 689-691`
- **Root Cause**: `_exp_f32(a_log_val)` overflows FP32 to `+Inf` for `a_log_val >= 88.73`, while `_softplus_f32(-100.0)` flushes via `ex2.approx.ftz.f32` to `0.0`. Line `690` computes `g_val = -mul_rn_f32(+Inf, 0.0) = NaN`, poisoning both `out` and `ssm_states` with `NaN`. In exact FP64, `exp(89) * softplus(-100) = 1.67e-5` -> `decay = 0.9999833` (completely finite).
- **B300 Probe Evidence (`5a`)**:
  - `A_log=88.0, x=-100`: `out_nan=False, st_nan=False, out_err=6.104e-05`
  - `A_log=89.0, x=-100`: `out_nan=True, ref_nan=False, st_nan=True`
  - `A_log=90.0 / 100.0, x=-100`: `out_nan=True, ref_nan=False, st_nan=True`

#### [E1 — CONFIRMED / MEDIUM] `>30,000×` Softplus Accuracy Cliff at `x = -10.0` Due to `lg2.approx.f32(1 + exp(x))` Cancellation
- **Where**: `kernels/sm100/gdn.py:495-504`
- **Root Cause**: For `x < -10.0`, `_softplus_f32` uses `t - 0.5*t^2` (`rel_err ~ 3e-8`). At `x >= -10.0`, it switches to `_lg2_approx_f32(1.0 + t) * _LN2`, where `1.0 + 4.5e-5` loses ~14 bits of mantissa plus `lg2.approx` (~1.5e-7) error. When multiplied by `exp(A_log)`, error amplifies exponentially.
- **B300 Probe Evidence (`5b-exact`, FP32 `dt_bias`, `a=0`, `k=0`, `beta≈0`)**:
  - `A_log = 10.0`:
    - `x = -10.001`: `got=0.368256 / ref=0.368256` (`rel_err = 3.24e-08`)
    - `x = -9.999`: `got=0.367142 / ref=0.367520` (`rel_err = 1.03e-03`, **31,800× worse!**)
    - `x = -9.500`: `got=0.191947 / ref=0.192308` (`rel_err = 1.88e-03`)
  - `A_log = 11.0`:
    - `x = -10.001`: `got=0.066172 / ref=0.066172` (`rel_err = 1.01e-06`)
    - `x = -9.500`: `got=0.011259 / ref=0.011316` (`rel_err = 5.09e-03`)

---

## Part 2: Verifier & Benchmark Audit (All 6 KDA Verifier Defenses)

Audited files:
- `tests/gpu/test_gdn_sm100.py`
- `runs/bench_gdn_sm100.py`

### 6-Defense Gap Inventory

| KDA Defense | Status | Concrete Gaps Found |
|---|---|---|
| **1. Fresh random seed + hidden holdout** | **GAP (`confirmed`)** | `test_gdn_sm100.py` hardcodes all seeds (`42+B`, `123+qkv_dim`, `777`, `2000+rep`, `5000+step`); no randomized per-run seed salt or holdout geometry/distribution suite. |
| **2. Explicit legal input specification** | **GAP (`confirmed`)** | Missing tests for: `pad_slot_id >= 0` (`decode_step`), non-contiguous outer strides (`ssm_states[1::2]`, `conv_state[1::2]`, `conv_state[:, :D, :]`), 2B/8B-aligned slices (`conv_bias[1:]`, `conv_weight[1:]`, `out` slice, bf16 `A_log`/`dt_bias`/`norm_w` slices), `D >= 256` with `D % 8 != 0` (`D=257, 258`), `B * HV > 65535`, negative/3D `col_off` rejection, `use_qk_l2norm=False`, `H == HV` & `H = 1` GQA extremes, `num_slots == 0`, aliasing (`out == mixed_qkvz`, `out == z`), and explicit documentation that duplicate valid slot indices in a batch are UB. |
| **3. Post-timing in-place mutation + CUDA Graph replay** | **GAP (`confirmed`)** | `test_gdn_sm100.py:334-343` only mutates 5/10 inputs (never `A_log`, `dt_bias`, `norm_w`, `conv_weight`, `conv_bias`), and ONLY captures `B=16, HV=32` (**never captures `*_rmsnorm_c4` 4-CTA cluster at `B=1,2`**!). `runs/bench_gdn_sm100.py` has **zero** CUDA Graph capture, **zero** replay check, and **zero** correctness check! |
| **4. Stress probes** | **GAP (`confirmed`)** | `test_gdn_ood_extremes_and_empty_batch` only tests `A_log in [-4, 2]`, `a in [-80, 80]`, and `B=4, HV=8` (only hits `c4`, never `1cta_rmsnorm` or `plain`); omits `A_log >= 89` + `x = -100` NaN probe, omits FP32 `dt_bias` near `-10.0`, omits `conv1d_update` extreme/bitwise-shift probes, omits `> 4 GiB` 64-bit state offset probe. |
| **5. Strict elementwise tolerances & honest benchmarking** | **GAP (`confirmed`)** | `test_gdn_sm100.py:380-381` 20-step evolution checks ONLY `cosine_similarity > 0.9995` (completely blind to global scale errors — a `2×` scaling bug passes `cos = 1.0000`!). `atol/rtol = 2e-2..5e-2` are 10×–100× looser than true kernel accuracy (`~1e-4`), with no `rel_l2` check. **Critical benchmark flaws in `runs/bench_gdn_sm100.py`** detailed below. |
| **6. Real model traces / realistic distributions + FP64 ref** | **GAP (`suspect`)** | Has exact FP64 references, but (a) never cross-validates against `sglang` Triton in `pytest` (purely self-written reference), and (b) uses only isotropic `torch.randn` (no realistic heavy-tailed / channel-skewed Qwen3.5/Drama3 activation distributions or one-hot/sparse keys). |

### Critical Benchmark Audit: `runs/bench_gdn_sm100.py` (Measured Live on B300)

Three methodological defects make `runs/bench_gdn_sm100.py`'s output misleading:
1. **Idle-GPU Eager `torch.cuda.Event` CPU Launch-Latency Confounding (`bench_gdn_sm100.py:55-66`)**:
   Calling `s.record(); fn(); e.record(); torch.cuda.synchronize()` on an idle GPU includes **~24–45 µs of Python/CUDA launch latency** inside the GPU timer. Because `tri_dec_norm` launches 2 Triton kernels + allocates `_layer_norm_fwd` outputs (`out=None`) while `fso_dec_norm` launches 1 AOT kernel with pre-allocated `out=out_fso`, eager timing fabricates fake `1.20×–1.39×` speedups at FP32 `B=1, 4, 8` where true Cold-L2 CUDA Graph FSO is **slower than Triton (`0.74×–0.90×`)**, and conversely masks FSO's real `1.07×–1.25×` wins at `B=64, 128`.
2. **Broken Cold-L2 Claim (`bench_gdn_sm100.py:90`)**:
   `n_rot = max(2, min(16, ...))` caps `n_rot <= 16`, shrinking the rotating state slab far below the claimed `>= 384 MiB (>= 3× B300 126 MiB L2)` at small `B`: `BF16 B=1` is **16 MiB (0.13× L2)**, `FP32 B=1` is **32 MiB (0.25× L2)**, `BF16 B=4` is **64 MiB (0.51× L2)**, `FP32 B=4` & `BF16 B=8` are **128 MiB (1.0× L2)**.
3. **Zero Correctness Verification & Unused CUPTI**:
   `bench_gdn_sm100.py` never compares FSO vs Triton outputs/states (and `flashinfer.testing.bench_gpu_time_with_cupti` is installed on B300 yet unused).

#### True Cold-L2 Multi-Slab CUDA Graph vs `bench_gdn_sm100.py` Eager (Live B300, Drama 3 `H=16, HV=32, K=V=128`, `>= 384 MiB` Uncapped Rotation)

| Dtype | B | Eager Tri (Idle GPU) | Eager FSO (Idle GPU) | Eager Spd (Fake) | True Cold-L2 CG Tri Dec | True Cold-L2 CG FSO Dec | **True Dec Spd** | True Cold-L2 CG Tri All | True Cold-L2 CG FSO All | **True All Spd** | True FSO Spec MBU% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 58.8 µs | 42.4 µs | 1.39× | 6.12 µs | 6.80 µs | **0.90×** | 8.51 µs | 9.39 µs | **0.91×** | 7.8% |
| FP32 | 4 | 58.9 µs | 45.6 µs | 1.29× | 7.88 µs | 10.64 µs | **0.74×** | 10.64 µs | 13.40 µs | **0.79×** | 19.9% |
| FP32 | 8 | 56.8 µs | 47.2 µs | 1.20× | 10.14 µs | 12.19 µs | **0.83×** | 13.00 µs | 14.88 µs | **0.87×** | 34.7% |
| FP32 | 16 | 57.4 µs | 51.3 µs | 1.12× | 17.70 µs | 17.14 µs | **1.03×** | 20.90 µs | 19.44 µs | **1.08×** | 49.3% |
| FP32 | 32 | 58.0 µs | 66.6 µs | 0.87× | 30.93 µs | 31.73 µs | **0.97×** | 34.11 µs | 35.23 µs | **0.97×** | 53.3% |
| FP32 | 64 | 78.0 µs | 89.1 µs | 0.88× | 55.97 µs | 52.36 µs | **1.07×** | 60.33 µs | 56.73 µs | **1.06×** | 64.6% |
| FP32 | 128 | 125.2 µs | 131.7 µs | 0.95× | 102.98 µs | 93.22 µs | **1.10×** | 111.25 µs | 98.66 µs | **1.13×** | 72.6% |
| BF16 | 1 | 58.5 µs | 42.3 µs | 1.38× | 6.27 µs | 5.20 µs | **1.21×** | 8.59 µs | 7.84 µs | **1.10×** | 5.1% |
| BF16 | 4 | 57.4 µs | 41.8 µs | 1.37× | 7.13 µs | 6.92 µs | **1.03×** | 9.86 µs | 9.71 µs | **1.02×** | 15.4% |
| BF16 | 8 | 57.8 µs | 42.7 µs | 1.35× | 8.13 µs | 7.85 µs | **1.04×** | 11.02 µs | 10.64 µs | **1.04×** | 27.1% |
| BF16 | 16 | 57.2 µs | 45.7 µs | 1.25× | 13.20 µs | 10.16 µs | **1.30×** | 16.46 µs | 13.06 µs | **1.26×** | 41.9% |
| BF16 | 32 | 57.5 µs | 53.3 µs | 1.08× | 22.77 µs | 18.45 µs | **1.23×** | 26.48 µs | 22.89 µs | **1.16×** | 46.2% |
| BF16 | 64 | 64.0 µs | 69.8 µs | 0.92× | 39.16 µs | 34.44 µs | **1.14×** | 44.83 µs | 39.28 µs | **1.14×** | 49.5% |
| BF16 | 128 | 98.3 µs | 100.5 µs | 0.98× | 74.69 µs | 62.09 µs | **1.20×** | 84.60 µs | 67.68 µs | **1.25×** | 54.9% |

*(Note: At FP32 `B=4, 8`, `sm100.py:185` switches off 4-CTA cluster `use_c4 = total_heads <= 64`, launching only 128 / 256 CTAs on 148 B300 SMs vs Triton's 512 / 1024 CTAs.)*

---

## Part 3: Concrete Tightening & Fix Proposals (Pending User Confirmation)

### A. Kernel / Op / Manifest Fixes
1. **Fix `B1/B2/B3` (Alignment crashes & TVM-FFI rejections)**:
   - In `kernels/sm100/gdn.py` (`sm100_gdn_conv1d_update`): gate `full_tile` on runtime 16B alignment of `qkvz_row_addr`, `out_row_addr`, `st_tile_addr`, `weight_base`, and 4B alignment of `bias_base` (or check `D % 8 == 0` / row alignment), falling back cleanly to the scalar tail path (using `_ldg_u16_addr` for `conv_weight` if not 8B-aligned) whenever any address or row stride is unaligned!
   - In `build/manifest_sm100.py`: relax `assumed_align` to match actual minimum legal element alignment: `2` for `decode.out`, `decode.A_log`, `decode.dt_bias`, `decode.norm_w`, `conv1d.mixed_qkvz`, `conv1d.conv_state`, `conv1d.conv_weight`, `conv1d.conv_bias`, `conv1d.out_qkv`; keep `16` only on `ssm_states` and `decode.mixed_qkv` (which `sm100.py` already enforces/copies to 16B alignment).
   - In `python/fish_scales_ops/_ops/gdn/sm100.py`: remove the broken `mixed_qkvz = mixed_qkvz[:, :D].contiguous()` assumption when `D % 8 != 0`, and check `conv_bias` / `conv_weight` / `out` alignment or delegate to the kernel's alignment-checked scalar path.
2. **Fix `C1` (`pad_slot_id` in `gdn.decode` & `decode_step`)**:
   - Add `pad_slot_id: int = -1` to `gdn.decode` (kernel + Python op + `torch.library` schema) checking `slot < 0 or slot >= num_slots or slot == pad_slot_id`, and forward `pad_slot_id` in `decode_step`.
3. **Fix `B4` (`grid.y > 65535`)**:
   - Launch `grid=[gx, HV, B]` (or `grid=[B * HV * cluster_v, 1, 1]` for `grid.x <= 2^31 - 1`), computing `batch_i = bidz, i_hv = bidy` (supports up to `B = 65535, HV = 65535`, or unlimited `B` if put in `grid.x`), and swap `conv1d_update` to `grid=[B, gx, 1]` so `B` uses `grid.x`.
4. **Fix `B5/B6/B7` (Validation, 3D `_flat_u16_storage`, atomic `decode_step`)**:
   - Reject `a_col_off < 0`, `b_col_off < 0`, `z_col_off < 0`.
   - Reject `z.ndim == 3` if `tuple(z.shape) != (B, HV, V)` or `z_col_off != 0`.
   - Replace `_flat_u16_storage` with general N-D `max_off` span calculation matching `_flat_u8_storage` (in uint16 units).
   - Validate all `decode_step` inputs before calling `conv1d_update`.
5. **Fix `D1/E1` (Numerical stability in `_softplus_f32` & `decay`)**:
   - In `kernels/sm100/gdn.py:689-691`: compute `g_val` without `Inf * 0.0` (e.g., if `sp_x == 0.0`, `g_val = 0.0`, or compute in log-space when `a_log_val > 80.0` and `x < -10.0`: `log(exp(a_log) * exp(x)) = a_log + x`, so `g_val = -_exp_f32(a_log_val + x)`!).
   - In `_softplus_f32`: widen the Taylor / `log1p` branch from `x < -10.0` to `x < -4.0` using 3rd-order `t * (1 - t * (0.5 - t / 3))` (max error `< 2e-7` across all `x <= -4.0`, completely eliminating the 30,000× cliff!).

### B. Verifier & Benchmark Tightening Proposals (Only Tighten; Never Loosen)
1. **`tests/gpu/test_gdn_sm100.py`**:
   - Add randomized seed salt (`os.environ.get("FSO_AUDIT_SEED")`) + dedicated holdout test cases.
   - Add regression tests for every confirmed bug: `B1/B2/B3` (odd `conv_bias`, odd `conv_weight`, `D=257/258` with padded `conv_state`, 2B-aligned `out`/`A_log`/`dt_bias`/`norm_w`), `B4` (`B=2048, HV=32`), `B5` (negative `col_off`, 3D `z` with `z_col_off`, wrong-shape 3D `z`), `B6` (3D non-contiguous `conv_state[1::2]` and `ssm_states[1::2]`), `B7` (atomic `decode_step`), `C1` (`decode_step(..., pad_slot_id=0)`), `D1` (`A_log=89, x=-100`), `E1` (FP32 `dt_bias` at `x=-9.999` with `A_log=10`).
   - Add `use_qk_l2norm=False`, `H==HV` / `H=1`, `num_slots==0`, `out==mixed_qkvz` / `out==z` alias tests, `>4 GiB` 64-bit state offset test (when VRAM >= 16 GiB), and cross-parity vs `sglang` Triton (when installed).
   - Upgrade CUDA Graph test to mutate **ALL 10 inputs** on **both** `c4` (`B=1, 2, HV=32`) and `1cta` (`B=16, HV=32`).
   - Tighten tolerances: add KDA `rel_l2 <= 5e-3` (FP32) / `1e-2` (BF16) and strict elementwise `assert_close` on the 20-step evolution (replacing cosine-similarity-only!).
2. **`runs/bench_gdn_sm100.py`**:
   - Replace idle-GPU eager `torch.cuda.Event` with multi-slab Cold-L2 CUDA Graph (or `flashinfer.testing.bench_gpu_time_with_cupti(..., cold_l2_cache=True, use_cuda_graph=True)`).
   - Remove the `min(16, ...)` cap on `n_rot` so total rotating state footprint is genuinely `>= 384 MiB (>= 3× L2)` at every `B` (or issue an explicit `>= 256 MiB` L2 flush before every timed replay).
   - Pass pre-allocated `out=` to `_layer_norm_fwd` for fair apples-to-apples comparison, and run a pre- and post-timing correctness assertion (including NaN/Inf check) against Triton / FP64.

---

*Audit complete. Stopping per `kda-hack-audit` protocol — awaiting confirmation before applying any kernel, op, manifest, or verifier changes.*

---

## Closure Verification Addendum (Commit `c58ba70` + `runs/bench_gdn_sm100.py`)

- **Re-Audit Target**: Local `/Users/aniya/agy_fso/fso_v2` (branch `feat/sm100-gdn-decode`, commit `c58ba70`) vs remote build `b300:~/fso_v2_gdn_fix` (all 8 files verified SHA-256 identical; all 7 AOT cubins freshly built `Dec 4 18:09` with `STACK:0 LOCAL:0`).
- **Audit Mode**: Strictly **read-only** on all kernels, ops, manifests, tests, and benchmarks.
- **Final Verdict**: **`PASS — 0 confirmed/suspect remaining`**

### 1. Per-Item Closure Status (`B1–B7`, `C1`, `D1`, `E1`, `H`)

| ID | Original Finding | Fix Verified (`file:line`) | Re-Audit Status | Independent B300 Evidence |
|---|---|---|---|---|
| **B1** | Fatal `CUDA_ERROR_MISALIGNED_ADDRESS` on `conv1d_update` `D>=256, D%8!=0, B>=2` (incl. all-pad) | `sm100.py:346-354` (`can_vec128` gate), `gdn.py:1072-1076,1099-1103,1175-1200` (multi-tile `c_end` scalar fallback) | **CLOSED (`clean`)** | Isolated probes `2a`, `2b`, `2k` (`D=257, 258`, active & all-pad) + `D=513, 777` multi-tile scalar: **all `rc=0: PASS`**, exact FP64 & bit-exact `conv_state`. |
| **B2** | Fatal `CUDA_ERROR_MISALIGNED_ADDRESS` on odd `conv_bias[1:]` (`data_ptr%4==2`) | `gdn.py:1010-1013` (2× `_ldg_u16_addr` in `_conv_pair_step`) | **CLOSED (`clean`)** | Isolated probes `2c` (`D=512`, `can_vec128=1` with `cb[1:]`) & `2d` (`D=513`, simultaneous `cw[1:]` + `cb[1:]`): **`rc=0: PASS`**. |
| **B3** | 6 TVM-FFI `Misaligned Tensor data` rejections on legal 2B/8B BF16 slices | `manifest_sm100.py:739-769` (relaxed to `align=2` except `mixed_qkv`/`ssm_states`), `sm100.py:215-216` (`clone(memory_format=contiguous_format)`), `gdn.py:1183-1186` (4× `_ldg_u16_addr`) | **CLOSED (`clean`)** | Isolated probes `2d–2i` (2B-aligned `conv_state`, `conv_weight`, `mixed_qkvz`, `out`, `A_log`, `dt_bias`, `norm_w`, `mixed_qkv` on `D=128, 256, 513, 777` & decode): **all `rc=0: PASS`**. |
| **B4** | `CUDA_ERROR_INVALID_VALUE` (`grid.y > 65535`) at `B=2048, HV=32` | `gdn.py:548,572-584,932-966` (`grid=[B*HV, gy, 1]`, `cluster=[1,4,1]`), `gdn.py:1063,1225-1231` (`grid=[B, gy, 1]`) | **CLOSED (`clean`)** | `B=2048, HV=32` (`grid.x=65536`) passes FP32 & BF16 `plain`/`rmsnorm`, `conv1d_update`, AND direct AOT `sm100_gdn_decode_bf16_rmsnorm_c4` `cluster=(1,4,1)` at `grid=[65536, 4, 1]` (`rel_l2 < 5e-3`). |
| **B5** | Validation bypasses (negative `col_off`, 3D `z` + `z_col_off!=0`, wrong-shape 3D `z`) | `sm100.py:83-86,119-124` (`validate_decode_inputs`) | **CLOSED (`clean`)** | All 5 illegal cases raise `ValueError` cleanly (`test_regression_b5_decode_validation_bypasses` PASS). |
| **B6** | `_flat_u16_storage` truncated 3D non-contiguous `conv_state` span by `2*D` | `sm100.py:20-28` (general N-D `max_off` span), `gdn/__init__.py:16-20` (explicit `STATE_LEN == 3` & unique-slot contract) | **CLOSED (`clean`)** | Exact span match verified on `big_conv[1::2]` & `big_conv[:, :384, :]`, plus `ssm_states[1::2]` & non-contiguous `mixed_qkv` (strided even & odd) PASS. |
| **B7** | Non-atomic `decode_step` mutated `conv_state` before `decode` validation failed | `gdn/__init__.py:133-149` (pre-validates via `validate_decode_inputs` before `conv1d_update`) | **CLOSED (`clean`)** | Invalid `mixed_ba`, `norm_weight`, and `mixed_qkvz` raise `ValueError` with `conv_state` bit-identical (`test_regression_b7_atomic_decode_step` PASS); `B=0` `decode_step` PASS. |
| **C1** | `decode_step(..., pad_slot_id >= 0)` corrupted `ssm_states[pad_slot_id]` & wrote garbage | `gdn.py:544,593`, `sm100.py:178,279`, `_ops/gdn/__init__.py:39,124`, `gdn/__init__.py:73,176` | **CLOSED (`clean`)** | `pad_slot_id=0` verified in `decode` & `decode_step` (FP32 & BF16, `B=1,4,8,16`, incl. CUDA Graph replay flipping `slot 0 <-> 2`): `conv_state[0]` & `ssm_states[0]` bit-exact untouched, `out[0] == 0.0`. |
| **D1** | Finite `A_log>=89 + x=-100` produced `Inf * 0.0 = NaN` in `out` & `ssm_states` | `gdn.py:446-461` (`_decay_f32` log-space evaluation for `x < -16.0` & clamp for `a_log > 22.0`) | **CLOSED (`clean`)** | 225-point `(A_log, x)` matrix (`A_log in [-100 .. 1e30]`, `x in [-200 .. 1e20]`): **`nan_count = 0`**, exact parity vs FP64. *(Standard IEEE FP32 addition overflow when `a + dt_bias > FLT_MAX` e.g. `2e38 + 2e38 = +Inf` with `A_log=-100` yields `0*Inf=NaN`, outside finite `x` domain.)* |
| **E1** | `>30,000×` softplus relative-error cliff across `x = -10.0` | `gdn.py:429-442` (4th-order Horner `log1p(exp(x))` for `x < -4.0`) | **CLOSED (`clean`)** | Continuous across `-16.001/-15.999`, `-10.001/-9.999`, `-4.001/-3.999`: worst relative error across all 225 points is **`3.964e-06`** (at `A_log=4.0, x=-3.999`, down from `5.09e-03`). |
| **H** | Dead code (`_process_pair_f32_regs`, `row_step4`, `_ldg_cs_v2_u32_addr`, `base.py` helpers) & stale docstring | `gdn.py:7-28` (accurate docstring), dead helpers removed in `gdn.py` & `base.py` | **CLOSED (`clean`)** | Verified clean diff with zero dead helpers or misleading docs. |

### 2. Verifier & Benchmark Closure (All 6 KDA Defenses)

| KDA Defense | Closure Status | Verification Evidence |
|---|---|---|
| **1. Fresh seed + holdout** | **CLOSED (`clean`)** | `FSO_AUDIT_SEED` salt wired throughout `test_gdn_sm100.py`; verified live with unseen fresh seed `FSO_AUDIT_SEED=987654321` (**`117 passed in 9.68s`**) + holdout heavy-tailed channel-skewed & one-hot sparse key suite. |
| **2. Explicit legal input spec** | **CLOSED (`clean`)** | Contract documented in `gdn/__init__.py:16-20`; regression tests cover `B1–B7`, `C1`, `use_qk_l2norm=False`, `H==HV`/`H==1`, `num_slots==0`, aliasing, and 2B/8B slices. |
| **3. CUDA Graph ALL-input mutation** | **CLOSED (`clean`)** | `test_gdn_decode_step_cuda_graph_all10_mutation` mutates ALL 10 inputs + valid↔`pad_slot_id=0`/`-1` flips on both `c4` (`B=1,2`) and `1cta` (`B=16`); independently verified on `B=1,4,8,16` (new `c4` thresholds). |
| **4. Stress probes** | **CLOSED (`clean`)** | Covers `D1/E1` extreme gates across `plain`/`c4`/`1cta`, bitwise-exact `conv_state` shift on `0x8000/0xBF80/0xFF7F/0xC000`, `>5.0 GiB` 64-bit state offset (verifying non-wrap at `slot_hi - 2048`), and 1000-call zero-leak check. |
| **5. Strict tolerances & honest benchmark** | **CLOSED (`clean`)** | Strict `rel_l2 <= 5e-3` (FP32) / `1e-2` (BF16) + elementwise `assert_close` added to all tests including 20-step evolution (zero loosening). `runs/bench_gdn_sm100.py` rebuilt with uncapped `>=384 MiB` Multi-Slab Cold-L2 CUDA Graphs, pre-allocated Triton `out=`, SM `torch.mul` copy floor (`6.69 TB/s`), pre/post telemetry (`2032 MHz` locked), pre/post Triton parity + NaN/Inf assertions, and `mbu_copy < 100%` sanity alarm. |
| **6. Realistic distributions + FP64 + Triton cross-parity** | **CLOSED (`clean`)** | Exact overflow-safe FP64 reference (`_decay_scalar_fp64`) + live `test_gdn_cross_parity_vs_sglang_triton` (all 6 cases pass, zero skips) + heavy-tailed channel-skewed holdout suite. |

### 3. Live Hardened Benchmark Output (`runs/bench_gdn_sm100.py` on B300, Commit `c58ba70`)

- **Device**: NVIDIA B300 SXM6 AC | Spec `8.00 TB/s` | SM Cold-L2 Copy Floor **`6.69 TB/s`** | SM Clock `2032 MHz` (pre & post) | Triton `_layer_norm_fwd out=`: `True` | Pre & post parity checks: **ALL PASS**.
- **FP32 State (Drama 3 `H=16, HV=32, K=V=128`, `>=384 MiB` Cold-L2 CG)**:
  - `B=1`: `Tri 6.09 µs` vs `FSO 6.91 µs` (`0.88×` dec / `0.90×` all)
  - `B=4` (`c4` tuned): `Tri 7.82 µs` vs `FSO 8.45 µs` (`0.92×` dec / `0.93×` all, improved from `0.74×`)
  - `B=8` (`c4` tuned): `Tri 10.10 µs` vs `FSO 11.11 µs` (`0.91×` dec / `0.87×` all, improved from `0.83×`)
  - `B=16 / 32 / 64 / 128`: FSO beats Triton **`1.04× / 1.11× / 1.12× / 1.12×`** dec (**`1.05× / 1.05× / 1.10× / 1.15×`** full step), reaching **`74.7%` Spec / `89.3%` Copy-Floor MBU** at `B=128` (`+0.43 ms` saved / 30L).
- **BF16 State (Drama 3 `H=16, HV=32, K=V=128`, `>=384 MiB` Cold-L2 CG)**:
  - `B=1 / 4 / 8 / 16 / 32 / 64 / 128`: FSO beats Triton across ALL batch sizes at **`1.38× / 1.26× / 1.14× / 1.36× / 1.27× / 1.15× / 1.20×`** dec (**`1.27× / 1.19× / 1.14× / 1.32× / 1.20× / 1.16× / 1.26×`** full step), reaching **`55.2%` Spec / `65.9%` Copy-Floor MBU** at `B=128` (`+0.52 ms` saved / 30L).

### 4. NCU & Sanitizer Verification (Gate-3 / Gate-5 Closure)

- **NCU Hardware Counter Permission Status on B300 (`ERR_NVGPUCTRPERM`)**:
  - Verified live under `~/bin/gpulock "aniya: ncu-check" timeout -k 5 60 /home/aniya/opt/cuda-13.0/nsight-compute-2025.3.1/ncu --set basic --launch-count 1 ...`:
    ```text
    ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.
    ```
  - **Verified Gate-3/Gate-5 Substitutes** (inspected against `b300:~/fso_v2_b300`, SHA-256 identical to commit `c58ba70`):
    - **`cuobjdump -res-usage` & `-sass` across all 7 SM100 GDN cubins**:
      - Zero register spills / stack / slow integer divisions: **`STACK:0`, `LOCAL:0`, `LDL/STL=0`, `IDIV=0`** on all 7 cubins (`REG`: `32–42` FP32, `55–64` BF16, `58` Conv1D).
      - Streaming evict-first 128-bit memory ops confirmed in SASS: **`LDG.E.EF.128`** (`2–3` per kernel) and **`STG.E.EF.128`** (`2–4` per kernel).
      - PDL & Cluster DSMEM instructions confirmed in SASS: **`ACQBULK`** + **`PREEXIT`** on all 7 cubins; **`UCGABAR_ARV`** + **`UCGABAR_WAIT`** (2 arrive/wait pairs = 4 instructions) on both `sm100_gdn_decode_{fp32,bf16}_rmsnorm_c4`.
    - **Same-session Cold-L2 Copy-Floor MBU% (`runs/bench_gdn_sm100.py`)**: SM `torch.mul` copy floor **`6.69 TB/s`** (`2032 MHz` locked), FP32 `B=128` **`89.3%` Copy-Floor MBU** (`74.7%` Spec), BF16 `B=128` **`65.9%` Copy-Floor MBU** (`55.2%` Spec), plus Drama 3 CUPTI end-to-end profiling.
- **`compute-sanitizer` Full 4-Tool Sweep on `c58ba70` (`b300:~/fso_v2_b300`)**:
  - Executed under `~/bin/gpulock "aniya: kda-sanitizer" timeout -k 5 180` covering **all 7 SM100 GDN cubins** (`fp32_plain` `s4`/`s1`, `fp32_rmsnorm_c4` `cluster=(1,4,1)`, `fp32_rmsnorm` `1cta`, `bf16_plain`, `bf16_rmsnorm_c4` `cluster=(1,4,1)`, `bf16_rmsnorm` `1cta`, `conv1d_update` vec128 `D=512` with `conv_bias[1:]`, `conv1d_update` scalar `D=257` with padded `conv_state` + `conv_weight[1:]` + `conv_bias[1:]`, and PDL `decode_step` with `pad_slot_id=0`):
    - `--tool memcheck` : **`ERROR SUMMARY: 0 errors`**
    - `--tool racecheck`: **`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`**
    - `--tool initcheck`: **`ERROR SUMMARY: 0 errors`**
    - `--tool synccheck`: **`ERROR SUMMARY: 0 errors`**


