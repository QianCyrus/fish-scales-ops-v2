# fish-scales-ops (V2)

[English](README.md) | [简体中文](README_zh.md) | [Benchmark Guide & Results](bench/README.md) | [Unified Perf Table](bench/BENCHMARK_SUMMARY.md)

**Pure CuTe-DSL + Offline CPU-Only AOT + TVM-FFI + Pure-Python `torch.library`** GPU kernel library covering NVIDIA Hopper (**H200 `sm_90a`**) and NVIDIA Blackwell (**B200 / B300 `sm_100f` / `sm_103a`** and **RTX 5090 `sm_120a`**).

**fish-scales-ops V2** delivers **100% `0.3.0` public API & contract parity** (59 `torch.ops` schemas, 85 function signatures, `torch.compile(fullgraph=True)`, and first-call CUDA Graph capture safety) while eliminating C++ CUDA extensions, eliminating runtime NVRTC/JIT compilation, enforcing **zero dead or Pareto-dominated cubins** across all **422** shipped kernels (verified by 3-layer static + dynamic Gate 7), and keeping `import fish_scales_ops` completely free of `cutlass` and `tvm_ffi` imports.

---

## Key Features

- **Zero Runtime JIT & Zero C++ Extensions**: All **422** Pareto-optimal GPU kernels (`167` `sm_90a` + `133` `sm_100f` + `122` `sm_120a`) are authored in pure Python **CuTe-DSL** and compiled offline on CPU (`CUDA_VISIBLE_DEVICES=""`) via isolated `spawn` workers into architecture-specific shared libraries (`libfso_kernels_sm90a.so`, `libfso_kernels_sm100.so` / `libfso_kernels_sm103a.so`, `libfso_kernels_sm120a.so`) using **TVM-FFI** with atomic content-hash bundle seals.
- **Clean, Instant Import & First-Call CUDA Graph Capture**: `import fish_scales_ops` loads neither `cutlass` nor `tvm_ffi` and emits zero `DeprecationWarning`s. Kernels are lazily loaded per device via `dlopen` + `tvm_ffi.load_module` on first call and are safe for direct first-call CUDA Graph capture across core ops (`35.5×` faster 12-bucket capture on H200; `~0.62 s` vs `30–40 s` cold JIT on B300; see the SM120 shared-expert side-stream pre-capture note below).
- **Modular Base+Arch Inheritance & Parameterized Routing**: Architecture-specific dispatch is cleanly organized under `_ops/{quant,dense,moe,attention,comm,gdn}/{base,sm90,sm100,sm120}.py` via lazy `ArchDispatcher`, with routing thresholds externalized into schema-validated JSON tables (`tuned/{sm90a,sm100,sm120a}.json`) packaged alongside `.so` binaries.
- **7-Gate Automated CI & Independent KDA Adversarial Audits**: Every compiled kernel is audited directly from its embedded `.o` CUDA ELF (`STACK=0, LOCAL=0, REG<=cap`, pairwise cubin SHA256 uniqueness, `sm_90a` SASS stage-release checks, and **3-layer Gate 7 static + dynamic dispatch reachability ensuring zero dead cubins**) and verified against pure FP64 references, OOD inputs, and post-timing in-place mutated CUDA Graph replays (modeled after [NVlabs/kda](https://github.com/NVlabs/kda)).

---

## Project Architecture & Annotated File Structure

The repository enforces a strict **4-layer unidirectional architecture** separating **Public API Contracts**, **Modular `_ops` Dispatch & Externalized `tuned/` Policies**, **Shared `_core/` Runtime Engine**, and **Offline CPU-Only `kernels/` + `build/` Compilation**:

```text
.
├── build/                                   # [Layer 4 - Build Only] Offline CPU-only AOT compiler & 7-gate CI
│   ├── aot_build.py                         #   Isolated spawn-worker CuTe-DSL -> .o/.cubin -> .so linker + SHA256 cache + copies tuned/*.json to _lib/
│   ├── gates.py                             #   7 automated CPU CI gates (contract, surface, clean import, tuned schema, AST, ELF/SASS, zero-dead-cubin)
│   ├── manifest.py                          #   Aggregates sm_120a kernel manifest (122 kernels)
│   ├── manifest_{dense,moe,attn,comm}.py    #   Per-family sm_120a KernelSpec & fake-arg factories
│   ├── manifest_sm100.py                    #   B200/B300 sm_100f/sm_103a kernel manifest (133 kernels)
│   └── manifest_sm90.py                     #   H200 sm_90a kernel manifest (167 kernels)
│
├── kernels/                                 # [Layer 4 - Build Only] Pure Python CuTe-DSL GPU kernel sources (never imported at runtime)
│   ├── common/                              #   Shared CuTe-DSL math, epilogue, sync, and SM120 MMA primitives
│   ├── sm90/                                #   H200 sm_90a (167 kernels; strictly physically isolated from Blackwell)
│   │   ├── common.py                        #     WGMMA / TMA / DSMEM helpers & stage-release primitives
│   │   ├── quant.py                         #     1×128 & 128×128 FP8 quantization and sorted MoE gather
│   │   ├── dense_gemm.py                    #     TWO_SETS TMA+WGMMA, Swap-AB, in-cluster DSMEM Split-K
│   │   ├── moe_glue.py                      #     Router topk, compact/sorted routing, combine
│   │   └── moe_gemm.py                      #     5 grouped WGMMA families (2×1×1 Split-Gate/Up, 2-WG SwiGLU, masked)
│   ├── sm100/                               #   B200/B300 sm_100f/sm_103a (133 kernels)
│   │   ├── quant.py                         #     MXFP8/BSFP8 quantizers & 128×4 atom scale repacking
│   │   ├── bs_gemm.py                       #     tcgen05 UMMA Peak GEMM (double-buffered cp.async sRes) & Fused Quant-Out
│   │   ├── smallm_gemm.py                   #     Swap-AB DSMEM Split-K (s2/s4) & Persistent decode kernels
│   │   ├── epi_math_f32x2.py                #     Vectorized f32x2 GELU / bias / BF16 unpack epilogue math
│   │   ├── moe_glue_sm100.py                #     8-CTA DSMEM cluster routing, slot-tile builder, zero-SMEM combine
│   │   ├── moe.py                           #     7-Warp Fused FC1+FC2 (224-thread mSched reset), Slot Decode, 128×{128,192,256} Prefill (MXFP8 + MXFP4A8)
│   │   ├── gdn.py                           #     Streaming GDN decode (FP32/BF16 state, 4-CTA DSMEM Gated-RMSNorm) & warp Conv1D
│   │   └── _vendor/flashinfer_sm100_blockscaled/  # NVIDIA BSD-3-Clause vendored SM100 base templates + TRIM.diff
│   └── sm120/                               #   RTX 5090 sm_120a (122 kernels)
│       ├── quant.py                         #     1×32 / 1×128 / 128×128 quantizers & UE8M0 repacking
│       ├── dense_{mxfp8,bsfp8,smallm}.py    #     QMMA.SF Hybrid Stream-K, 2-CTA/SM m16_rt1 Small-M, single-launch 32×64, Split-K, BSFP8/BF16 GEMMs
│       ├── moe_{glue,grouped}.py            #     Zero-SMEM reg256 topk, 8-CTA cluster routing + WS 3D-TMA decode/prefill/masked/compact MoE
│       ├── attn_{prefill,paged_prefill,decode_paged}.py  # D=32..256 MXFP8 Flash Attention (unfolded softmax + V-tail sanitizer)
│       └── comm_p2p.py                      #     PCIe Gen5 P2P all_reduce, reduce_scatter, fused moe_combine_p2p[_rmsnorm]
│
├── python/fish_scales_ops/                  # [Layers 1-3 - Runtime Package] Zero cutlass, zero runtime JIT
│   ├── __init__.py                          #   [Layer 1] Public package root (lazy fso.comm, fso.gdn, fso.moe_shared, zero-warning import)
│   ├── dense/, moe/, moe_shared/, attention/, comm/, gdn/  # [Layer 1] High-level user-facing Python API modules
│   ├── compat/, gemm/                       #   [Layer 1] Frozen 0.3.0 compatibility layer & deprecated alias surface
│   ├── _arch.py, _env.py, _build_info.py    #   [Layer 3] SM capability probing, env knobs, package metadata
│   ├── _core/                               #   [Layer 3] Shared runtime engine (single source of truth across all families)
│   │   ├── device_ctx.py                    #     DeviceContext + lazy per-device ArchDispatcher (~30 ns steady-state lookup)
│   │   ├── loader.py                        #     Lazy dlopen(libcute_dsl_runtime.so) + tvm_ffi.load_module + tuned JSON cache
│   │   ├── routing.py, config.py            #     Thin host router (batch_invariant precedence, Grid bounds, family select)
│   │   ├── buffers.py, workspace.py         #     CUDA-Graph-safe per-device scratch & Stream-K/MoE workspace pools
│   │   └── fast_divmod.py                   #     Host-side magic-multiplier fast divmod helpers
│   ├── _ops/                                #   [Layer 2] Pure-Python torch.library registration & modular Base+Arch dispatch
│   │   ├── register.py                      #     59 torch.ops schemas + 5 FakeTensor registrations (torch.compile fullgraph=True)
│   │   ├── _align.py                        #     TMA & vector memory alignment guards
│   │   ├── quant/{__init__,base,sm90,sm100,sm120}.py      # QuantBase template + per-arch quantization launchers
│   │   ├── dense/{__init__,base,sm90,sm100,sm120}.py      # DenseBase contract + per-arch Pareto tile routers & launchers
│   │   ├── moe/{__init__,base,sm90,sm100,sm120}.py        # MoEBase scaffolding + per-arch routing, grouped GEMM & combine
│   │   ├── attention/{__init__,base,sm90,sm100,sm120}.py  # Prefill/Paged/Decode bases + SM120 dispatch & non-SM120 fallback
│   │   ├── comm/{__init__,base,sm120}.py                  # CommBase CUDA IPC plumbing + SM120 P2P collective launchers
│   │   └── gdn/{__init__,base,sm100}.py                   # GdnBase contract + SM100 streaming GDN decode & Conv1D launchers
│   ├── _lib/                                #   (Build output, gitignored) Compiled libfso_kernels_*.so, kernels_meta*.json, tuned_*.json
│   └── include/fso/activation_contract.h    #   Auto-generated C header of activation enum codes (from spec/quant_contract.py)
│
├── tuned/                                   # [Layer 2 - Policy Config] Schema-validated offline routing tables (sm90a/sm100/sm120a.json)
├── spec/                                    # Single-source quantization/activation contract & tuning JSON schema
├── contracts/0.3.0/                         # Frozen 0.3.0 API snapshots (59 schemas, 85 sigs, arch matrices) & 31 contract tests
├── tests/                                   # Hardened modular pytest suite (conftest, utils/, cpu/, gpu/, quant/, dense/, moe/, attention/, comm/)
├── bench/                                   # Cold-L2 MBU & Dual-Clock MFU benchmark scripts + README{,_zh}.md + BENCHMARK_SUMMARY.md
├── tools/                                   # Contract snapshotter (snapshot_contract.py), frozen pytest runner & cold-start bench
└── docs/                                    # Final H200 sign-off (h4_sm90_report.md) & KDA audit reports (hack-audit*.md)
```

### How the Architecture Works Together

1. **Lazy Multi-Arch Inheritance (`ArchDispatcher` + `base.py` / `sm{90,100,120}.py`)**:
   - `_core/device_ctx.py` provides **`ArchDispatcher`**, which stores a `{9: SM90, 10: SM100, 12: SM120}` registry with zero CUDA calls at import time. On first execution on any GPU, it lazily instantiates the matching arch subclass and caches it per `device.index` (~30 ns lookup, heterogeneous multi-GPU ready).
   - Every operator family under `_ops/` has a `base.py` (`QuantBase`, `DenseBase`, `MoEBase`, `PrefillBase`/`PagedPrefillBase`/`DecodeBase`, `CommBase`, `GdnBase`) holding shared validation, buffer allocation, tuned-table setup, and explicit default refusals for unsupported ops; each `sm{90,100,120}.py` subclass overrides only its hardware-specific launch and kernel selection logic.
2. **3-Stage Funnel Routing & Decoupled JSON Config (`tuned/` → `_core/routing.py` → `_ops/<family>/sm*.py`)**:
   - `build/aot_build.py` copies `tuned/{sm90a,sm100,sm120a}.json` into `_lib/` alongside each `.so`; `_core/loader.py` lazily loads and caches it in memory per arch.
   - `_core/routing.py` acts as a thin host router handling cross-arch policy precedence (`batch_invariant` overrides forced routes), SM-aware Grid bounds, and coarse family selection (e.g., Small-M decode vs general GEMM).
   - Each arch subclass (`sm90.py`, `sm100.py`, `sm120.py`) then selects the single Pareto-optimal kernel symbol for the exact `(M, N, K)` regime (decode Swap-AB/Split-K, mid-M 1-wave, or large-M CLC/Stream-K) and launches it via `_core/loader.py` (cached TVM-FFI handle; zero runtime JIT).

### Layer Ownership & Isolation Summary

| Layer / Directory | Execution Phase | Responsibility | Isolation Rule |
|---|---|---|---|
| `kernels/` + `build/` | **Offline Build Only** (CPU) | CuTe-DSL kernel authoring, isolated `spawn` AOT `.o`/`.so` build, 7-gate CI | Never imported at runtime; `kernels/sm90/` physically isolated from Blackwell |
| `python/fish_scales_ops/_core/` | **Runtime** | `ArchDispatcher`, lazy `dlopen` + TVM-FFI loader, graph-safe scratch pools, thin router | Zero `cutlass` imports; `tvm_ffi` loaded lazily only on first GPU launch |
| `python/fish_scales_ops/_ops/` | **Runtime** | Pure-Python `torch.library` schemas + `{base,sm90,sm100,sm120}` Pareto routing | 100% of manifest cubins must be reachable here (enforced by Gate 7) |
| `python/fish_scales_ops/{dense,moe,attention,comm,gdn,compat}/` | **Runtime** | Stable user-facing APIs & `0.3.0` backward-compatibility layer | Frozen against `contracts/0.3.0/` (enforced by Gates 1–2) |
| `tuned/` + `spec/` | **Build & Runtime** | Declarative routing thresholds & single-source activation/quantization contracts | Schema-validated by Gate 4; tuning decoupled from `.so` binaries |
| `tests/` + `contracts/` + `bench/` | **Verification** | Hardened FP64/OOD/CUDA-Graph correctness, Cold-L2 MBU / Dual-Clock MFU perf & KDA regressions | Strict `0.3.0` subprocess isolation & post-timing mutated replay checks |

---

## Operator Catalog (6 Families, 422 Pareto-Optimal AOT Kernels)

| Family | Public API Surface | Supported Formats & Fusions | Arch Counts (`sm_90a` / `sm_100f` / `sm_120a`) | Pareto Kernel Specializations |
|---|---|---|---|---|
| **1. Quantization** (`quant`) | `fso.dense.quantize_activation`, `fso.compat.{quantize_1x32*, quantize_1x128*, quantize_128x128*, silu_chunk_mul_quantize*, repack_fp8_*_scales}` | `1×32` MXFP8 (UE8M0), `1×128` & `128×128` Block-FP8, fused SwiGLU quant, MoE grouped/sorted gather-quant, `128×4` atom / per-row scale repack | `12` / `16` / `10` (**38**) | Vectorized packed / narrow / wide / grouped / sorted quantizers (`q128×128` `4.63×` on 5090, `9.10×` on B300) |
| **2. Dense GEMM** (`dense`) | `fso.dense.{prepare_weight, linear, linear_quantized, activation_contract, supported, describe}`, `fso.compat.{linear_mxfp8, linear_fp8, linear_qx, linear_bf16}` | `MXFP8`, `Block-FP8`, `BF16`; fused `bias`, `residual`, `gelu_erf`, fused MXFP8 output quant (`linear_quantized`); `K==0` & misaligned-residual safe | `124` / `70` / `61` (**255**) | **sm_90a**: `TWO_SETS` TMA+WGMMA + Swap-AB + DSMEM Split-K; **sm_100f**: `tcgen05` UMMA 1-wave/CLC Peak + double-buffered `cp.async` `sRes` + 1-WG Quant-Out + Swap-AB `s2/s4`; **sm_120a**: `QMMA.SF` Hybrid Stream-K + single-launch `32×64` + 2-CTA/SM `m16_rt1` Small-M + Split-K + BSFP8/BF16 |
| **3. Grouped MoE** (`moe`, `moe_shared`) | `fso.moe.{prepare_experts, layer, transient_bytes, supported, describe}`, `fso.moe_shared.{prepare_experts, layer, transient_bytes, supported}`, `fso.compat.{moe_router_topk, moe_build_routing*, moe_combine*, linear_*_grouped_*}` | Top-K routing (`f32`/`bf16`), compact/sorted/slot-tile dispatch, `-1` padded bucket & EP=2 remote-expert skipping, fused FC1+SwiGLU+Quant, fused FC1+FC2 (`sm_100f`), fused shared expert (`fso.moe_shared` on `sm_100f`), fused FC2+Combine, `MXFP4A8` (`format="mxfp4"`, `sm_100f`), `FSO_BATCH_INVARIANT=1` (`sm_90a`) | `31` / `40` / `34` (**105**) | **sm_90a**: 5 WGMMA families (`Cluster 2×1×1` Split-Gate/Up, 2-WG SwiGLU, masked); **sm_100f**: 8-CTA DSMEM cluster routing, 7-Warp Fused FC1+FC2, Slot Decode, `128×{128,192,256}` Prefill (MXFP8 + MXFP4A8); **sm_120a**: zero-SMEM `reg256` topk, 8-CTA cluster routing, WS 3D-TMA decode/prefill/masked/compact |
| **4. MXFP8 Flash Attention** (`attention`) | `fso.attention.{flash_attn_fwd, mxfp8_fwd, mxfp8_paged_prefill_fwd, plan_paged_prefill, mxfp8_decode_paged_fwd, plan_decode_paged, pre_quantize_*, quantize_*}` | `D ∈ {32, 64, 128, 256}`, causal/non-causal, GQA (`Hq/Hkv > 16`), ragged paged prefill & paged KV decode (Split-KV), unfolded softmax, `0x7F` KV-tail V sanitizer, `softmax_scale==0.0` safe; clean SDPA/refusal on non-`sm_120` | `0` / `0` / `12` (**12**) | Contiguous prefill (`D=32..256`), ragged paged prefill (`D=32..256`), paged decode (`D=32..256`, Fat-CTA & Split-KV) |
| **5. PCIe Gen5 P2P Comm** (`comm`, lazy) | `fso.comm.{prepare, workspace_bytes, supported, describe, all_reduce, reduce_scatter, moe_experts, moe_combine_reduce}` | 2-GPU PCIe Gen5 P2P (`PHB`, `Exclusive_Process` & CUDA Graph safe), zero-atomic push/pull, optional fused `residual + RMSNorm`, fused `moe_combine + P2P all_reduce` (bit-exact across ranks) | `0` / `0` / `5` (**5**) | `p2p_selftest`, `p2p_allreduce[_rmsnorm]`, `moe_combine_p2p[_rmsnorm]` |
| **6. GDN Decode & Conv1D** (`gdn`, lazy) | `fso.gdn.{decode, conv1d_update, decode_step, supported}` | Streaming FP32/BF16 GDN decode (`K=V=128`), optional fused Gated-RMSNorm, 4-CTA DSMEM split-V, causal Conv1D (`W=4`), `pad_slot_id` & zero-copy `z`/`a`/`b` views | `0` / `7` / `0` (**7**) | `sm100_gdn_decode_{fp32,bf16}_{plain,rmsnorm,rmsnorm_c4}`, `sm100_gdn_conv1d_update` |

**AOT Library Inventory**: `libfso_kernels_sm90a.so` (**167** kernels) + `libfso_kernels_sm100.so` (**133** kernels; optional dedicated `libfso_kernels_sm103a.so` auto-preferred on B300 `(10, 3)`) + `libfso_kernels_sm120a.so` (**122** kernels) = **422 Pareto-optimal kernels** (all `STACK=0, LOCAL=0`, **0 unreachable or dynamically shadowed cubins**).

### Operator Support Matrix

Legend: **Native CuTe AOT** = single arch-native CuTe-DSL AOT kernel; **Multi-AOT** = multi-kernel CuTe-DSL AOT pipeline (e.g. quant/routing + GEMM + combine or split-K + reduce); **PyTorch compat** = PyTorch fallback/reference path provided for contract compatibility; **Unsupported** = `supported() == False` / raises `NotImplementedError`.

| Operator / API Surface | H200 (`sm_90a`) | B200 / B300 (`sm_100f` / `sm_103a`) | RTX 5090 (`sm_120a`) |
|---|---|---|---|
| `fso.dense.linear` (`bsfp8` / `1×128`) & `fso.compat.linear_fp8` | **Native CuTe AOT / Multi-AOT** (WGMMA + Swap-AB + DSMEM Split-K; BF16 `x` adds `1×128` quant) | **Multi-AOT** (`prepare_weight(..., format="bsfp8")` converts to MXFP8 at load time for `fso.dense.linear`; `fso.compat.linear_fp8` repacks `1×128` scales + `tcgen05` UMMA) | **Native CuTe AOT / Multi-AOT** (`prepare_weight(..., format="bsfp8")` converts to MXFP8 at load time for `fso.dense.linear`; `fso.compat.linear_fp8` runs WS-TMA BSFP8 DP & Split-K) |
| `fso.dense.linear` (`mxfp8` / `1×32`) | **Unsupported** (Hopper has no MXFP8 MMA) | **Native CuTe AOT / Multi-AOT** (`tcgen05` UMMA Peak / Swap-AB; BF16 `x` adds `1×32` quant) | **Native CuTe AOT / Multi-AOT** (QMMA.SF DP / Small-M / Split-K) |
| `fso.dense.linear_quantized` (fused MXFP8 out) | **Unsupported** | **Native CuTe AOT / Multi-AOT** (`sm100_qout_*`; BF16 `x` adds `1×32` quant) | **Native CuTe AOT / Multi-AOT** (`dense_mxfp8_quant_*` / Split-K reduce-quant) |
| `fso.compat.linear_bf16` | **Multi-AOT FP8 quantized GEMM** (`quantize_1x128_contract` + `quantize_128x128` + AOT FP8 GEMM; requires `K % 128 == 0`, `N % 8 == 0`) | **Multi-AOT FP8 quantized GEMM** (`quantize_1x128_packed` + `quantize_128x128` + `repack_fp8_wgt_scales` + AOT FP8 GEMM; requires `K % 128 == 0`, `N % 16 == 0`) | **Native CuTe AOT** (`dense_bf16_sm120`) |
| `fso.compat.repack_mxfp8_scales` | **Unsupported** | **PyTorch compat** (tensor permute/view repack into `128×4` atom layout; AOT replacement tracked in P2) | **Native CuTe AOT** (`repack_ue8m0_per_row_sm120`) |
| `fso.moe.layer` (`bsfp8` / `mxfp8`) | **Multi-AOT** (`bsfp8` only: routing + gather-quant + WGMMA grouped + combine; `mxfp8` unsupported) | **Multi-AOT** (`mxfp8` native; `bsfp8` converted to MXFP8 at load time: cluster routing + gather-quant + fused FC1+FC2 / slot / prefill + combine) | **Multi-AOT** (`mxfp8` native; `bsfp8` converted to MXFP8 at load time: cluster routing + gather-quant + WS 3D-TMA grouped + combine) |
| `fso.moe.layer` (`mxfp4` / MXFP4A8) | **Unsupported** | **Multi-AOT** (`*_fp4` slot / fused FC1+FC2 / prefill) | **Unsupported** |
| `fso.moe_shared.layer` (fused shared expert) | **Unsupported** | **Multi-AOT** (unified virtual experts `E..E+S-1` inside SM100 persistent MoE; `mxfp8` / `mxfp4`) | **Unsupported** *(note: `fso.compat.moe_block_mxfp8_sm120` overlaps a separate shared expert on a side stream; see pre-capture note below)* |
| `fso.attention.flash_attn_fwd` | **PyTorch compat** (`torch.nn.functional.scaled_dot_product_attention`) | **PyTorch compat** (`torch.nn.functional.scaled_dot_product_attention`) | **PyTorch compat** (`torch.nn.functional.scaled_dot_product_attention`) |
| `fso.attention.mxfp8_{fwd,paged_prefill_fwd,decode_paged_fwd}` | **Unsupported** (raises naming `flash_attn_fwd`) | **Unsupported** (raises naming `flash_attn_fwd`) | **Native CuTe AOT** (`D ∈ {32, 64, 128, 256}`, prefill / paged prefill / Split-KV decode) |
| `fso.comm.*` (2-GPU PCIe Gen5 P2P) | **Unsupported** | **Unsupported** | **Native CuTe AOT / Multi-AOT** (`p2p_allreduce[_rmsnorm]`, `moe_combine_p2p[_rmsnorm]`) |
| `fso.gdn.{decode,conv1d_update,decode_step}` | **Unsupported** | **Native CuTe AOT / Multi-AOT** (streaming FP32/BF16 GDN + 4-CTA DSMEM Gated-RMSNorm + Conv1D) | **Unsupported** |

---

## Software Engineering & Maintainability Management

1. **Contract-First Compatibility (`contracts/0.3.0/` + Gates 1–2)**: All 59 `torch.ops` schemas, 85 signatures, 5 `FakeTensor` registrations, and frozen `test_public_surface.py` are machine-checked on CPU before any GPU run.
2. **Orthogonal Modularity & Physical Isolation**: Runtime code splits cleanly along `(family, arch)` with shared infrastructure centralized in `_core/`; `kernels/sm90/` is physically isolated from Blackwell so Hopper stability can never regress during Blackwell development.
3. **Configuration-Driven Policies (`tuned/` + `spec/` + Gate 4)**: Routing cutoffs live in schema-validated JSON tables (`tuned/*.json`), and activation enums are single-sourced from `spec/quant_contract.py` into `include/fso/activation_contract.h`.
4. **Reproducible CPU-Only Offline AOT (`build/aot_build.py` + Gate 3)**: Builds run with `CUDA_VISIBLE_DEVICES=""` in isolated `spawn` workers (`max_tasks_per_child=1`) with SHA256 content-hash caching; Gate 3 enforces clean import (`-W error::DeprecationWarning`, zero `cutlass`/`tvm_ffi`/CUDA init).
5. **7-Gate Automated CI (`build/gates.py`)**: Contract snapshot (Gate 1), frozen public surface (Gate 2), clean import (Gate 3), tuning schema (Gate 4), host AST lint (Gate 5), `.o` ELF `cuobjdump` audit (`STACK=0, LOCAL=0, REG<=cap`, pairwise SHA256 uniqueness, `sm_90a` SASS stage-release — Gate 6), and **3-layer zero-dead-cubin reachability (Gate 7: static AST + dynamic dispatch sweeps + manifest justification completeness)** preventing manifest rot and shadowed cubins.
6. **Independent KDA Adversarial Audits & Hardened Pytest (`tests/` + `docs/hack-audit*.md`)**: Modeled after [NVlabs/kda](https://github.com/NVlabs/kda), verifying dequantized FP64 exactness, per-row `max_row_rel_l2`, `0x7F` KV-tail poisoning, `softmax_scale==0.0`, `K==0`, misaligned residuals, and post-timing OOD CUDA Graph mutation replays, with all 7 confirmed findings permanently fixed and covered by regression tests.

---

## Verified Performance Highlights

> Full consolidated cross-arch benchmark table in **[bench/BENCHMARK_SUMMARY.md](bench/BENCHMARK_SUMMARY.md)**; detailed methodology, hardware ceilings, Cold-Copy Floors, and run commands in **[bench/README.md](bench/README.md)** ([中文版](bench/README_zh.md)).

All memory-bound benchmarks enforce **Cold-L2 weight rotation** (`>= 2×..5×` L2) inside CUDA Graphs with live SM clock telemetry and post-timing mutated replay checks:

- **NVIDIA H200 SXM5 (`sm_90a`)** — `167` kernels, `4.145 TB/s` Cold-Copy Floor ([docs/h4_sm90_report.md](docs/h4_sm90_report.md)):
  - **Cold-Start**: 12-bucket Dense CUDA Graph capture **`0.75 s`** vs `0.3.0` `26.61 s` (**`35.5×` faster**); 12-bucket MoE **`0.90 s`** vs `3.07 s` (**`3.41×`**).
  - **MoE (All 9 Official Suites, 139 cells)**: **129 / 139 wins (`92.8%`)**, `-3.27%` geomean, **9/9 suites win**; `fso_30a3 M=64` reaches **`3,978.5 GB/s` (`96.0%` Copy-Floor MBU)**; `M=8192` reaches **`662.4 TF`** (`1.13×`).
  - **Dense & Quant**: `dense_A/B/C` win medians `-1.94%..-3.51%` (`cubic_4096`: **`1,397 TF` / `70.6%` MFU**); Quant & Glue **`1.04×`** (`moe_topk` up to **`1.61×`**).
- **NVIDIA GeForce RTX 5090 (`sm_120a`)** — `122` kernels, `1,515–1,524 GB/s` Cold-Copy Floor:
  - **Issue #6 2× 5090 PCIe Gen5 P2P (`fso.comm`)**: Fused `combine + all-reduce` delta **`+1.79 µs`** (`M=1`)..**`+6.50 µs`** (`M=64`), **`2.45×–3.33×` faster** than `0.3.0` NCCL, bit-exact, `0` atomics, **`50.1 GB/s`** BusBW (`90.2%` of 55.6 GB/s ceiling).
  - **Issue #6 Qwen3.5-35B-A3B EP=2 MoE**: **10 / 10 wins (`1.06×–1.11×` vs `0.3.0`; `1.09×–2.26×` vs `sglang` Triton FP8)**, **`1,693 GB/s`** (`94.7%` GDDR7 spec).
  - **Issue #12 TP2 LLM, Attention & Quant**: All `M=32` TP2 rows win **`1.05×–1.21×`** (48L `bf16 x` **`592.6 µs`**, `-38.6%` vs cuBLAS); `decode_bf16x_16x2560x4096` **`1.10×`**; MXFP8 Attention **`1.02×–2.80×`** (`decode D=256` `16.82 µs`, `paged_prefill D=128` `371.7 TF`); `q128×128` **`4.63×`**.
  - **Qwen3.5-35B-A3B TP2/EP2 (`sglang 0.5.20` E2E & SM120 Opts)**: Zero-SMEM `reg256` topk **`1.67–1.76 µs`** (`2.3×` faster, beats community Triton); low-K staging + 2-CTA/SM `m16_rt1` cuts 40L TP2 Dense `M=32` by **`-314 µs (1.38×)`** (`shared_dn` **`4.79×`**); real-weight E2E `sglang 0.5.20` TP2/EP2 delivers **`1.22×–1.75×`** decode speedup across `B=1..64` (`B=1: 2.11 ms / 474 tok/s`, `B=32: 6.73 ms / 4,755 tok/s`, `nsys` GPU graph wall **`-95 µs/step`**, boot `55.6 → 41.2 s`, `cos=0.99984` / `8/8` top-1 vs pre-opt).
- **NVIDIA B300 SXM6 AC (`sm_103`)** — `133` kernels, `6.33–6.69 TB/s` Cold-Copy Floor:
  - **Cold-Start & Quant**: First `dense.linear` **`617.5 ms`** (`dlopen`) vs `0.3.0` `~30–40 s` cold JIT; `q128×128` **`9.10×`** (`107.7 µs` / `1,869 GB/s`).
  - **Issue #13 MoE (34 workloads)**: Family B Uniform **10 / 13 wins** (`M=64` **`6,032 GB/s` = `95.3%` Copy-Floor MBU**, `M=1280` **`1.09×`**); Zipf **6 / 7 wins** (up to **`1.10×`**, **`907.8 TF`**); `B_ep2 M=1024` **`1.25×`**; padded `512|1` overhead reduced `+35.0% → +22.7%`; native `MXFP4A8` pure GEMM hits **`5.88 TB/s` (`92.7%` Copy-Floor MBU)** and **`2,982 TF` (`61.6%` Live MFU)**.
  - **Issue #12 Audio Tower & 48L LLM**: Double-buffered `cp.async` swizzled `sRes` cuts `M=1079` 195-layer Audio Tower by `-71 µs` to **`1,521.2 µs` (`1.02×` vs `0.3.0`, `-21.7%` vs cuBLAS)**; 48L LLM `bf16 x` wins **`1.01×–1.05×`** (`M=1,16,48,64`), `o M=2048` (`2b`) **`15.85 µs`** (`-28.8%` vs cuBLAS).
  - **SM100 GDN (`fso.gdn`) & Drama 3 Full-Stack E2E (`C=128`)**: Streaming `fso.gdn` hits **`96.1 µs`** FP32 full step at `B=128` (**`1.15×`** vs Triton, **`74.7%` Spec / `89.3%` Copy-Floor MBU**) and **`1.14×–1.38×`** across all `B=1..128` in BF16 (`67.6 µs` at `B=128`); Drama 3 full-stack (`MXFP4A8 MoE + GDN + 4L MXFP8 boundary MoE + selective Dense`) cuts `C=128` decode step **`15.54 → 9.44–9.47 ms`** (**`1.64×–1.65×`** vs `sglang_bsfp8`, **`1.81×`** vs `sglang_bf16`), lifts E2E throughput **`4,825 → 6,755–6,834 fps` (`1.40×–1.42×`)**, and saves **`20.3 GB` VRAM (`-37.8%`)** (or **`9.62 ms / 32.35 GB`** with BF16 audio tower).

---

## Quick Start

### 1. Prerequisites

- **Runtime**: Python `>= 3.10`, CUDA `13.0+`, PyTorch `>= 2.11`, `apache-tvm-ffi >= 0.1.11`
- **Build-time only (AOT compilation)**: `nvidia-cutlass-dsl` (never imported at runtime) + CUDA toolkit (`cuobjdump` for Gate 6)

### 2. Offline CPU-Only AOT Build & 7-Gate Verification

```bash
# Build for H200 (sm_90a — 167 kernels)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_90a --jobs 16

# Build for B200 / B300 (sm_100f — 133 kernels)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_100f --jobs 12

# Build for RTX 5090 (sm_120a — 122 kernels)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_120a --jobs 16

# Run all 7 static, contract, import, AST, ELF/SASS, and zero-dead-cubin gates
CUDA_VISIBLE_DEVICES="" python3 build/gates.py
```

### 3. Install & Pytest Suite

```bash
pip install --no-build-isolation -e python
PYTHONPATH=python python3 -c "import fish_scales_ops as fso; print(fso.build_info())"

pytest tests/cpu/                  # Zero-GPU unit, contract, and routing tests
pytest tests/ -m "not perf"        # Full silicon correctness & 0.3.0 parity suite
pytest -m perf -v -s               # Roofline Cold-L2 MBU & Dual-Clock MFU benchmarks
```

---

## Usage Examples

```python
import torch
import fish_scales_ops as fso

# 1. Dense MXFP8 / Block-FP8 Linear + Fused Quantized Output
x = torch.randn(64, 2560, dtype=torch.bfloat16, device="cuda")
w = torch.randn(4096, 2560, dtype=torch.bfloat16, device="cuda")
bias = torch.randn(4096, dtype=torch.bfloat16, device="cuda")
dw = fso.dense.prepare_weight(w, format="mxfp8")  # format="bsfp8" on sm_90
y = fso.dense.linear(x, dw, bias=bias, activation="gelu_erf")
yq, sy = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")  # sm_100 / sm_120

# 2. Grouped MoE Layer
experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")  # format="bsfp8" on sm_90
topk_ids, topk_w, _ = fso.compat.moe_topk_from_logits(logits, topk=8, renormalize=True)
out = fso.moe.layer(x_moe, experts, topk_ids, topk_w)

# 3. MXFP8 Flash Attention & 2-GPU PCIe Gen5 P2P Collectives (sm_120a)
q_fp8, q_s = fso.attention.pre_quantize_q(q)
k_fp8, k_s = fso.attention.pre_quantize_k(k)
v_fp8, v_s = fso.attention.pre_quantize_v(v)
attn_out = fso.attention.mxfp8_fwd(q_fp8, q_s, k_fp8, k_s, v_fp8, v_s, causal=True)

comm = fso.comm.prepare(world_size=2, rank=rank, max_tokens=4096, hidden=2048)
comm.connect(peer_handles)  # gathered [comm0.export_handle(), comm1.export_handle()]
ar_out, res_out = fso.comm.all_reduce(x_ar, comm, residual=res, norm_weight=gamma)

# 4. Streaming GDN Decode & Causal Conv1D (sm_100f / sm_103a)
gdn_out = fso.gdn.decode_step(
    mixed_qkvz, mixed_ba, conv_state, conv_weight, A_log, dt_bias,
    ssm_states, state_indices, scale=128**-0.5, norm_weight=norm_w, pad_slot_id=-1,
)
```

---

## Legal Input & Concurrency Specification

- `K == 0` is handled consistently across dense entrypoints (evaluating epilogues on zero matmul output).
- `quantize_1x32*` uses IEEE `maxNum` for block amax: finite + `NaN` blocks preserve the `NaN` element (`0x7F`) in the quantized FP8 output, while `±Inf` saturates to max finite FP8 (`±448 × 2^127`).
- Per-device scratch pools (`_core/buffers.py`, `_core/workspace.py`) target single-stream sequential and CUDA Graph execution (synchronize externally before launching concurrent ops on separate streams on the same device).
- On `sm_120a`, Hybrid Stream-K `linear` and pure Data-Parallel `linear_quantized` may differ slightly by FP32 split reduction order (`rel_l2 <= 1.5e-4`); set `FSO_DISABLE_STREAMK=1` for bit-exact DP parity.
- **SM120 shared-expert CUDA Graph pre-capture requirement**: `fso.compat.moe_block_mxfp8_sm120` runs the shared expert on a lazily created per-device side stream (`DeviceContext.get_side_stream()`) when `overlap_shared=True` (the default unless `FSO_MOE_BLOCK_OVERLAP=0`). Because CUDA forbids creating a new stream inside an active CUDA Graph capture, callers using `overlap_shared=True` MUST execute one eager warmup call before graph capture (or pass `overlap_shared=False` / set `FSO_MOE_BLOCK_OVERLAP=0`).

---

## License

Licensed under the **Apache License 2.0** (see root [LICENSE](LICENSE) and `python/pyproject.toml`). Vendored SM100 base templates under `kernels/sm100/_vendor/flashinfer_sm100_blockscaled/` are Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES and retain their upstream **BSD-3-Clause** `LICENSE` (reproduced in root [LICENSE](LICENSE) and bundled into binary distributions) and `TRIM.diff`.
