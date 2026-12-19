# fish-scales-ops (V2)

[English](README.md) | [简体中文](README_zh.md) | [Benchmark Guide & Results](bench/README.md) | [Unified Perf Table](bench/BENCHMARK_SUMMARY.md)

**fish-scales-ops V2** (`0.4.0`) provides CuTe-DSL GPU kernels for Hopper (H200), Blackwell data center GPUs (B200 / B300) and RTX 5090. The Python package preserves the 59 `torch.ops` schemas and 85 function signatures in [the 0.3.0 contract](contracts/0.3.0/).

---

## Key Features

- **Offline compilation.** Build the CuTe-DSL kernels on CPU. Python registers the operators through `torch.library` and loads the matching TVM-FFI library on first use. Importing `fish_scales_ops` loads neither `cutlass` nor `tvm_ffi`.
- **Architecture-specific dispatch.** Each operator family selects kernels using device capabilities, tensor shapes and the [tuning tables](tuned/). Core operators support CUDA Graph capture. Warm up the SM120 shared-expert side stream before capture as described below.
- **Verification.** Seven CPU checks cover the public contract, import behavior, routing, binary resources and dispatch reachability. GPU tests cover numerical results and CUDA Graph replay.

**Upgrading an existing installation?** Rebuild every target you deploy from the same checkout as the Python package. See [Quick Start](#quick-start) for SM120 compatibility and multi-architecture builds, and [architecture-specific dispatch](#architecture-specific-dispatch) for kernel selection.

---

## Project Architecture & Annotated File Structure

The repository enforces a strict **4-layer unidirectional architecture** separating **Public API Contracts**, **Modular `_ops` Dispatch & Externalized `tuned/` Policies**, **Shared `_core/` Runtime Engine**, and **Offline CPU-Only `kernels/` + `build/` Compilation**:

```text
.
├── build/                                   # [Layer 4 - Build Only] Offline CPU-only AOT compiler & 7-gate CI
│   ├── aot_build.py                         #   Isolated spawn-worker CuTe-DSL -> .o/.cubin -> .so linker + SHA256 cache + copies tuned/*.json to _lib/
│   ├── gates.py                             #   7 automated CPU CI gates (contract, surface, clean import, tuned schema, AST, ELF/SASS, zero-dead-cubin)
│   ├── manifest.py                          #   Aggregates sm_120a kernel manifest (155 kernels)
│   ├── manifest_{dense,moe,attn,comm}.py    #   Per-family sm_120a KernelSpec & fake-arg factories
│   ├── manifest_sm100.py                    #   B200/B300 sm_100f/sm_103a kernel manifest (180 kernels)
│   └── manifest_sm90.py                     #   H200 sm_90a kernel manifest (168 kernels)
│
├── kernels/                                 # [Layer 4 - Build Only] Pure Python CuTe-DSL GPU kernel sources (never imported at runtime)
│   ├── common/                              #   Shared CuTe-DSL math, epilogue, sync, and SM120 MMA primitives
│   ├── sm90/                                #   H200 sm_90a (168 kernels; modular hubs + submodules, isolated from Blackwell)
│   │   ├── common.py                        #     WGMMA / TMA / DSMEM helpers & stage-release primitives
│   │   ├── quant.py                         #     1×128 (incl. fused RMSNorm+Quant) & 128×128 FP8 quant + sorted MoE gather
│   │   ├── dense_gemm.py                    #     TWO_SETS TMA+WGMMA, Swap-AB, in-cluster DSMEM Split-K
│   │   ├── moe_glue.py                      #     Router topk, compact/sorted routing, combine
│   │   └── moe_gemm.py                      #     5 grouped WGMMA families (2×1×1 Split-Gate/Up, 2-WG SwiGLU, masked)
│   ├── sm100/                               #   B200/B300 sm_100f/sm_103a (180 kernels; modular family hubs + submodules)
│   │   ├── quant.py                         #     MXFP8/BSFP8 quantizers & 128×4 atom scale repacking
│   │   ├── bs_gemm.py                       #     tcgen05 UMMA Peak GEMM (double-buffered cp.async sRes) & Fused Quant-Out
│   │   ├── smallm_gemm.py                   #     Swap-AB DSMEM Split-K (s2/s4) & Persistent decode kernels
│   │   ├── epi_math_f32x2.py                #     Vectorized f32x2 GELU / bias / BF16 unpack epilogue math
│   │   ├── moe_glue_sm100.py                #     8-CTA DSMEM cluster routing, slot-tile builder, zero-SMEM combine
│   │   ├── moe.py                           #     7-Warp Fused FC1+FC2 (224-thread mSched reset), Slot Decode, 128×{128,192,256} Prefill (MXFP8 + MXFP4A8)
│   │   ├── gdn.py                           #     Streaming GDN decode (FP32/BF16 state, 4-CTA DSMEM Gated-RMSNorm) & warp Conv1D
│   │   └── _vendor/flashinfer_sm100_blockscaled/  # NVIDIA BSD-3-Clause vendored SM100 base templates + TRIM.diff
│   └── sm120/                               #   RTX 5090 sm_120a (155 kernels; modular family hubs + submodules)
│       ├── quant.py                         #     1×32 / 1×128 / 128×128 quantizers & UE8M0 repacking
│       ├── dense_{mxfp8,bsfp8,smallm}.py    #     QMMA.SF Hybrid Stream-K, 2-CTA/SM m16_rt1 Small-M, single-launch 32×64, Split-K, BSFP8/BF16 GEMMs
│       ├── moe_{glue,grouped}.py            #     Zero-SMEM reg256 topk, 8-CTA cluster routing + WS 3D-TMA decode/prefill/masked/compact MoE
│       ├── attn_{prefill,paged_prefill,decode_paged}.py  # D=32..256 MXFP8 Flash Attention (unfolded softmax + V-tail sanitizer)
│       └── comm_p2p.py                      #     PCIe Gen5 P2P all_reduce, reduce_scatter, fused moe_combine_p2p[_rmsnorm]
│
├── python/fish_scales_ops/                  # [Layers 1-3 - Runtime Package] Zero cutlass, zero runtime JIT
│   ├── __init__.py                          #   [Layer 1] Public package root (lazy fso.comm, fso.gdn, fso.moe_shared, zero-warning import)
│   ├── quant/, dense/, moe/, moe_shared/, attention/, comm/, gdn/  # [Layer 1] High-level user-facing Python API modules
│   ├── compat/, gemm/                       #   [Layer 1] Frozen 0.3.0 compatibility layer & deprecated alias surface
│   ├── _arch.py, _env.py, _build_info.py    #   [Layer 3] SM capability probing, env knobs, package metadata
│   ├── _core/                               #   [Layer 3] Shared runtime engine (single source of truth across all families)
│   │   ├── device_ctx.py                    #     DeviceContext + lazy per-device ArchDispatcher
│   │   ├── loader.py                        #     Lazy dlopen(libcute_dsl_runtime.so) + tvm_ffi.load_module + tuned JSON cache
│   │   ├── routing.py, config.py            #     Thin host router (batch_invariant precedence, Grid bounds, family select)
│   │   ├── buffers.py, workspace.py         #     CUDA-Graph-safe per-device scratch & Stream-K/MoE workspace pools
│   │   └── fast_divmod.py                   #     Host-side magic-multiplier fast divmod helpers
│   ├── _ops/                                #   [Layer 2] Pure-Python torch.library registration & modular Base+Arch dispatch
│   │   ├── register.py                      #     59 torch.ops schemas + 5 FakeTensor registrations (torch.compile fullgraph=True)
│   │   ├── _align.py                        #     TMA & vector memory alignment guards
│   │   ├── quant/{__init__,base,sm90,sm100,sm120}.py      # QuantBase template + per-arch quantization launchers
│   │   ├── dense/{__init__,base,sm90,sm100,sm120}.py      # DenseBase contract + per-arch tile routers & launchers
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
   - `_core/device_ctx.py` provides **`ArchDispatcher`**, which stores a `{9: SM90, 10: SM100, 12: SM120}` registry with zero CUDA calls at import time. On first execution on any GPU, it lazily instantiates the matching arch subclass and caches it per `device.index`.
   - Every operator family under `_ops/` has a `base.py` (`QuantBase`, `DenseBase`, `MoEBase`, `PrefillBase`/`PagedPrefillBase`/`DecodeBase`, `CommBase`, `GdnBase`) holding shared validation, buffer allocation, tuned-table setup, and explicit default refusals for unsupported ops; each `sm{90,100,120}.py` subclass overrides only its hardware-specific launch and kernel selection logic.
2. **3-Stage Funnel Routing & Decoupled JSON Config (`tuned/` → `_core/routing.py` → `_ops/<family>/sm*.py`)**:
   - `build/aot_build.py` copies `tuned/{sm90a,sm100,sm120a}.json` into `_lib/` alongside each `.so`. The loader in `_core/loader.py` caches the tables and prefers the repository copy when available. Rerun a full build to package tuning changes and refresh the metadata and checksums.
   - `_core/routing.py` acts as a thin host router handling cross-arch policy precedence (`batch_invariant` overrides forced routes), SM-aware Grid bounds, and coarse family selection (e.g., Small-M decode vs general GEMM).
   - Each arch subclass (`sm90.py`, `sm100.py`, `sm120.py`) then selects the kernel for the exact `(M, N, K)` regime (decode Swap-AB/Split-K, mid-M 1-wave, or large-M CLC/Stream-K) and launches it via `_core/loader.py` (cached TVM-FFI handle; zero runtime JIT).

### Layer Ownership & Isolation Summary

| Layer / Directory | Execution Phase | Responsibility | Isolation Rule |
|---|---|---|---|
| `kernels/` + `build/` | **Offline Build Only** (CPU) | CuTe-DSL kernel authoring, isolated `spawn` AOT `.o`/`.so` build, 7-gate CI | Never imported at runtime; `kernels/sm90/` physically isolated from Blackwell |
| `python/fish_scales_ops/_core/` | **Runtime** | `ArchDispatcher`, lazy `dlopen` + TVM-FFI loader, graph-safe scratch pools, thin router | Zero `cutlass` imports; `tvm_ffi` loaded lazily only on first GPU launch |
| `python/fish_scales_ops/_ops/` | **Runtime** | Pure-Python `torch.library` schemas + `{base,sm90,sm100,sm120}` routing | Gate 7 requires dynamic coverage or an explicit justification for each kernel |
| `python/fish_scales_ops/{dense,moe,attention,comm,gdn,compat}/` | **Runtime** | Stable user-facing APIs & `0.3.0` backward-compatibility layer | Frozen against `contracts/0.3.0/` (enforced by Gates 1–2) |
| `tuned/` + `spec/` | **Build & Runtime** | Declarative routing thresholds & single-source activation/quantization contracts | Schema-validated by Gate 4; tuning decoupled from `.so` binaries |
| `tests/` + `contracts/` + `bench/` | **Verification** | Hardened FP64/OOD/CUDA-Graph correctness, Cold-L2 MBU / Dual-Clock MFU perf & KDA regressions | Strict `0.3.0` subprocess isolation & post-timing mutated replay checks |

---

## Operator Catalog (6 Families, 502 AOT Kernels)

| Family | Public API Surface | Supported Formats & Fusions | Arch Counts (`sm_90a` / `sm_100f` / `sm_120a`) | Kernel Specializations |
|---|---|---|---|---|
| **1. Quantization** (`quant`) | `fso.dense.quantize_activation`, `fso.compat.{quantize_1x32*, quantize_1x128*, quantize_128x128*, silu_chunk_mul_quantize*, repack_fp8_*_scales}` | `1×32` MXFP8 (UE8M0), `1×128` & `128×128` Block-FP8, fused SwiGLU quant, MoE grouped/sorted gather-quant, `128×4` atom / per-row scale repack | `12` / `18` / `10` (**40**) | Vectorized packed / narrow / wide / grouped / sorted quantizers |
| **2. Dense GEMM** (`dense`) | `fso.dense.{prepare_weight, linear, linear_quantized, activation_contract, supported, describe}`, `fso.compat.{linear_mxfp8, linear_fp8, linear_qx, linear_bf16}` | `MXFP4A8`, `MXFP8`, `Block-FP8`, `BF16`; fused `bias`, `residual`, `gelu_erf`, fused MXFP8 output quant (`linear_quantized`); `K==0` & misaligned-residual safe | `124` / `111` / `76` (**311**) | **sm_90a**: `TWO_SETS` TMA+WGMMA + Swap-AB + DSMEM Split-K; **sm_100f**: `tcgen05` UMMA 1-wave/CLC Peak + double-buffered `cp.async` `sRes` + 1-WG Quant-Out + Swap-AB `s2/s4`; **sm_120a**: `QMMA.SF` Hybrid Stream-K + single-launch `32×64` + 2-CTA/SM `m16_rt1` Small-M + Split-K + BSFP8/BF16 |
| **3. Grouped MoE** (`moe`, `moe_shared`) | `fso.moe.{prepare_experts, layer, transient_bytes, supported, describe}`, `fso.moe_shared.{prepare_experts, layer, transient_bytes, supported}`, `fso.compat.{moe_router_topk, moe_build_routing*, moe_combine*, linear_*_grouped_*}` | Top-K routing (`f32`/`bf16`), compact/sorted/slot-tile dispatch, `-1` padded bucket & EP=2 remote-expert skipping, fused FC1+SwiGLU+Quant, fused FC1+FC2 (`sm_100f`), fused shared expert (`fso.moe_shared` on `sm_100f` / `sm_103a`), fused FC2+Combine, `MXFP4A8` (`format="mxfp4"`, `sm_100f` / `sm_120a`), `FSO_BATCH_INVARIANT=1` (`sm_90a`) | `31` / `44` / `47` (**122**) | **sm_90a**: 5 WGMMA families (`Cluster 2×1×1` Split-Gate/Up, 2-WG SwiGLU, masked); **sm_100f**: 8-CTA DSMEM cluster routing, 7-Warp Fused FC1+FC2, Slot Decode, `128×{128,192,256}` Prefill (MXFP8 + MXFP4A8); **sm_120a**: zero-SMEM `reg256` topk, 8-CTA cluster routing, WS 3D-TMA decode/prefill/masked/compact |
| **4. MXFP8 Flash Attention** (`attention`) | `fso.attention.{flash_attn_fwd, mxfp8_fwd, mxfp8_paged_prefill_fwd, plan_paged_prefill, mxfp8_decode_paged_fwd, plan_decode_paged, pre_quantize_*, quantize_*}` | `D ∈ {32, 64, 128, 256}`, causal/non-causal, GQA (`Hq/Hkv > 16`), ragged paged prefill & paged KV decode (Split-KV), unfolded softmax, `0x7F` KV-tail V sanitizer, `softmax_scale==0.0` safe; clean SDPA/refusal on non-`sm_120` | `0` / `0` / `17` (**17**) | Contiguous prefill (`D=32..256`), ragged paged prefill (`D=32..256`), paged decode (`D=32..256`, Fat-CTA & Split-KV) |
| **5. PCIe Gen5 P2P Comm** (`comm`, lazy) | `fso.comm.{prepare, workspace_bytes, supported, describe, all_reduce, reduce_scatter, moe_experts, moe_combine_reduce}` | 2-GPU PCIe Gen5 P2P (`PHB`, `Exclusive_Process` & CUDA Graph safe), zero-atomic push/pull, optional fused `residual + RMSNorm`, fused `moe_combine + P2P all_reduce` (bit-exact across ranks) | `0` / `0` / `5` (**5**) | `p2p_selftest`, `p2p_allreduce[_rmsnorm]`, `moe_combine_p2p[_rmsnorm]` |
| **6. GDN Decode & Conv1D** (`gdn`, lazy) | `fso.gdn.{decode, conv1d_update, decode_step, supported}` | Streaming FP32/BF16 GDN decode (`K=V=128`), optional fused Gated-RMSNorm, 4-CTA DSMEM split-V, causal Conv1D (`W=4`), `pad_slot_id` & zero-copy `z`/`a`/`b` views | `0` / `7` / `0` (**7**) | `sm100_gdn_decode_{fp32,bf16}_{plain,rmsnorm,rmsnorm_c4}`, `sm100_gdn_conv1d_update` |

The three manifests define **502 kernels** (167 Hopper + 180 Blackwell data center + 155 RTX 5090). The optional `sm_103a` build uses the same [180 entries](build/manifest_sm100.py) as `sm_100f` and is counted once.

### Operator Support Matrix

Legend: **Native CuTe AOT** = single arch-native CuTe-DSL AOT kernel; **Multi-AOT** = multi-kernel CuTe-DSL AOT pipeline (e.g. quant/routing + GEMM + combine or split-K + reduce); **PyTorch compat** = PyTorch fallback/reference path provided for contract compatibility; **Unsupported** = `supported() == False` / raises `NotImplementedError`.

| Operator / API Surface | H200 (`sm_90a`) | B200 / B300 (`sm_100f` / `sm_103a`) | RTX 5090 (`sm_120a`) |
|---|---|---|---|
| `fso.dense.linear` (`bsfp8` / `1×128`) & `fso.compat.linear_fp8` | **Native CuTe AOT / Multi-AOT** (WGMMA + Swap-AB + DSMEM Split-K; BF16 `x` adds `1×128` quant) | **Multi-AOT** (`prepare_weight(..., format="bsfp8")` converts to MXFP8 at load time for `fso.dense.linear`; `fso.compat.linear_fp8` repacks `1×128` scales + `tcgen05` UMMA) | **Native CuTe AOT / Multi-AOT** (`prepare_weight(..., format="bsfp8")` converts to MXFP8 at load time for `fso.dense.linear`; `fso.compat.linear_fp8` runs WS-TMA BSFP8 DP & Split-K) |
| `fso.dense.linear` (`mxfp8` / `1×32`) | **Unsupported** (Hopper has no MXFP8 MMA) | **Native CuTe AOT / Multi-AOT** (`tcgen05` UMMA Peak / Swap-AB; BF16 `x` adds `1×32` quant) | **Native CuTe AOT / Multi-AOT** (QMMA.SF DP / Small-M / Split-K) |
| `fso.dense.linear` (`mxfp4` / MXFP4A8) | **Unsupported** | **Native CuTe AOT** (TMA unpack, `tcgen05`) | **Native CuTe AOT** (mixed block-scaled MMA) |
| `fso.dense.linear_quantized` (fused MXFP8 out) | **Unsupported** | **Native CuTe AOT / Multi-AOT** (`sm100_qout_*`; BF16 `x` adds `1×32` quant) | **Native CuTe AOT / Multi-AOT** (`dense_mxfp8_quant_*` / Split-K reduce-quant) |
| `fso.compat.linear_bf16` | **Multi-AOT FP8 quantized GEMM** (`quantize_1x128_contract` + `quantize_128x128` + AOT FP8 GEMM; requires `K % 128 == 0`, `N % 8 == 0`) | **Multi-AOT FP8 quantized GEMM** (`quantize_1x128_packed` + `quantize_128x128` + `repack_fp8_wgt_scales` + AOT FP8 GEMM; requires `K % 128 == 0`, `N % 16 == 0`) | **Native CuTe AOT** (`dense_bf16_sm120`) |
| `torch.ops.fish_scales_ops.repack_mxfp8_scales` | **Unsupported** | **Native CuTe AOT** (`repack_ue8m0_atom128x4_sm100`, single-launch `128×4` atom repack) | **Native CuTe AOT** (`repack_ue8m0_per_row_sm120`) |
| `fso.moe.layer` (`bsfp8` / `mxfp8`) | **Multi-AOT** (`bsfp8` only: routing + gather-quant + WGMMA grouped + combine; `mxfp8` unsupported) | **Multi-AOT** (`mxfp8` native; `bsfp8` converted to MXFP8 at load time: cluster routing + gather-quant + fused FC1+FC2 / slot / prefill + combine) | **Multi-AOT** (`mxfp8` native; `bsfp8` converted to MXFP8 at load time: cluster routing + gather-quant + WS 3D-TMA grouped + combine) |
| `fso.moe.layer` (`mxfp4` / MXFP4A8) | **Unsupported** | **Multi-AOT** (`*_fp4` slot / fused FC1+FC2 / prefill) | **Multi-AOT** (grouped MXFP4A8, SwiGLU, weighted reduction after FC2) |
| `fso.moe_shared.layer` (fused shared expert) | **Unsupported** | **Multi-AOT** (unified virtual experts `E..E+S-1` inside SM100 persistent MoE, with routed and shared experts both `mxfp8` or both `mxfp4`) | **Unsupported** *(note: `fso.compat.moe_block_mxfp8_sm120` overlaps a separate shared expert on a side stream; see pre-capture note below)* |
| `fso.attention.flash_attn_fwd` | **PyTorch compat** (`torch.nn.functional.scaled_dot_product_attention`) | **PyTorch compat** (`torch.nn.functional.scaled_dot_product_attention`) | **PyTorch compat** (`torch.nn.functional.scaled_dot_product_attention`) |
| `fso.attention.mxfp8_{fwd,paged_prefill_fwd,decode_paged_fwd}` | **Unsupported** (raises naming `flash_attn_fwd`) | **Unsupported** (raises naming `flash_attn_fwd`) | **Native CuTe AOT** (`D ∈ {32, 64, 128, 256}`, prefill / paged prefill / Split-KV decode) |
| `fso.comm.*` (2-GPU PCIe Gen5 P2P) | **Unsupported** | **Unsupported** | **Native CuTe AOT / Multi-AOT** (`p2p_allreduce[_rmsnorm]`, `moe_combine_p2p[_rmsnorm]`) |
| `fso.gdn.{decode,conv1d_update,decode_step}` | **Unsupported** | **Native CuTe AOT / Multi-AOT** (streaming FP32/BF16 GDN + 4-CTA DSMEM Gated-RMSNorm + Conv1D) | **Unsupported** |

---

## Software Engineering & Maintainability Management

1. **Contract-First Compatibility (`contracts/0.3.0/` + Gates 1–2)**: All 59 `torch.ops` schemas, 85 signatures, 5 `FakeTensor` registrations, and frozen `test_public_surface.py` are machine-checked on CPU before any GPU run.
2. **Orthogonal Modularity & Physical Isolation**: Runtime code splits cleanly along `(family, arch)` with shared infrastructure centralized in `_core/`; `kernels/sm90/` is physically isolated from Blackwell.
3. **Configuration-Driven Policies (`tuned/` + `spec/` + Gate 4)**: Routing cutoffs live in schema-validated JSON tables (`tuned/*.json`), and activation enums are single-sourced from `spec/quant_contract.py` into `include/fso/activation_contract.h`.
4. **Reproducible CPU-Only Offline AOT (`build/aot_build.py` + Gate 3)**: Builds run with `CUDA_VISIBLE_DEVICES=""` in isolated `spawn` workers (`max_tasks_per_child=1`) with SHA256 content-hash caching; Gate 3 enforces clean import (`-W error::DeprecationWarning`, zero `cutlass`/`tvm_ffi`/CUDA init).
5. **7-Gate Automated CI (`build/gates.py`)**: Contract snapshot (Gate 1), frozen public surface (Gate 2), clean import (Gate 3), tuning schema (Gate 4), host AST lint (Gate 5), `.o` ELF `cuobjdump` audit (`STACK=0, LOCAL=0, REG<=cap`, pairwise SHA256 uniqueness, `sm_90a` SASS stage-release — Gate 6), and **3-layer zero-dead-cubin reachability (Gate 7: static AST + dynamic dispatch sweeps + manifest justification completeness)** preventing manifest rot and shadowed cubins.
6. **Independent KDA Adversarial Audits & Hardened Pytest (`tests/` + `docs/hack-audit*.md`)**: Modeled after [NVlabs/kda](https://github.com/NVlabs/kda), verifying dequantized FP64 exactness, per-row `max_row_rel_l2`, `0x7F` KV-tail poisoning, `softmax_scale==0.0`, `K==0`, misaligned residuals, and post-timing OOD CUDA Graph mutation replays, with all 7 confirmed findings permanently fixed and covered by regression tests.

---

## Architecture-specific dispatch

These paths use the existing APIs. `M` denotes the number of rows after flattening the leading dimensions.

- **H200 · BSFP8 dense.** Selected two- and three-way Split-K kernels release pipeline stages only when they will be reused. For these two-way kernels, a partition with exactly two 128-element K blocks keeps scales in registers and preserves the order of accumulation. Other partition lengths use the general loop. [Split-K tests](tests/dense/test_sm90_splitk.py) cover uneven splits, output tails and replay with changed scales.
- **B200 / B300 · fused SiLU and MXFP8 quantization.** For BF16 gate/up pairs (`[..., 2 * I]`, `I` a positive multiple of 128), `fso.compat.silu_chunk_mul_quantize_1x32_fp8` uses 8×128 tiles by default for `1 ≤ M ≤ 24` with 16-byte-aligned buffers and fewer than `2³¹` packed scale words. Blocks processing valid rows also zero the packed UE8M0 padding. Other valid inputs use the existing wide or narrow kernels. The default row limit (`host_family_select.silu_1x32_decode_max_m`) is `24` in [sm100.json](tuned/sm100.json).
- **RTX 5090 · MXFP8 dense.** `fso.compat.linear_mxfp8` reuses launch plans without retaining user tensors or streams. For plain prequantized inputs and BF16 output at `33 ≤ M ≤ 63`, the dispatcher can merge two `32×64` tiles into one `64×64` tile when that saves a second wave of thread blocks. BF16 input, fused bias, residual or activation, quantized output and SM121 keep their previous tile selection. See the [wave boundary tests](tests/cpu/test_sm120_dense_one_wave.py).

### Comparing performance

The [benchmark tables](bench/BENCHMARK_SUMMARY.md) and [Hopper report](docs/h4_sm90_report.md) describe earlier builds. Follow the [benchmark guide](bench/README.md) to measure your build on the same GPU and shapes. Report eager calls separately from CUDA Graph replay. An operator average can hide regressions at individual shapes. For native MXFP4 shared experts, `0.3.0` has no equivalent implementation, so report standalone latency or compare two V2 builds.

---

## Quick Start

### 1. Prerequisites

- [Package requirements](python/pyproject.toml) include Python `>=3.10`, PyTorch `>=2.11` and `apache-tvm-ffi>=0.1.11`. Use a CUDA-enabled PyTorch build.
- For source builds, use the tested Python 3.12 environment with `gcc` on `PATH` for linking. For compilation and verification, install the CUDA Toolkit (including `ptxas` and `cuobjdump`), `nvidia-cutlass-dsl`, `setuptools>=77.0.3`, `wheel` and `pytest`. The tested environment uses CUDA 13.0, PyTorch `2.13.0+cu130`, `nvidia-cutlass-dsl==4.8.1` and `apache-tvm-ffi==0.1.16`.

### 2. Build and verify the AOT libraries

> **SM120 upgrade.** The Python launch code and compiled MXFP8 wrappers changed together. An intact older library and metadata can pass their own checksum checks and still be incompatible with the new Python package. Rebuild the full target and deploy Python with its complete `_lib/` directory, including `libfso_kernels_sm120a.so`, `kernels_meta.json` and `tuned_sm120a.json`. A `--family dense` build leaves the main library unchanged. Restart processes that loaded the old package.

From a clean checkout, run one build command per target you need, in sequence. On B300 the loader prefers a dedicated `sm_103a` build when present and otherwise uses `sm_100f`. Include `sm_100f` for B200. Rebuild both if you ship both.

```bash
# H200
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_90a --jobs 12
# B200 / B300
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_100f --jobs 12
# RTX 5090
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_120a --jobs 12
# Optional dedicated B300 build
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_103a --jobs 12

CUDA_VISIBLE_DEVICES="" python3 build/gates.py
```

### 3. Install and run regression tests

Run these commands from the repository root. The GPU tests check Split-K rounding and replay on H200, packed output bytes on B200/B300, and scale layouts and CUDA Graph replay on RTX 5090. Pytest skips tests for other architectures.

```bash
python3 -m pip install --no-build-isolation -e ./python
python3 -c "import fish_scales_ops as fso; print(fso.build_info())"
CUDA_VISIBLE_DEVICES="" python3 -m pytest -q tests/cpu/

python3 -m pytest -q -ra tests/dense/test_sm90_splitk.py \
    tests/gpu/test_sm100_silu_decode_bytes.py \
    tests/dense/test_sm120_mxfp8_eager_gpu.py
```

For the full suite, run `python3 -m pytest tests/ -m "not perf"`. To include differential tests, set `FSO_030_PATH` to the `python/` directory of a separate built `0.3.0` checkout. Run benchmarks separately with `python3 -m pytest -m perf -v -s`.

---

## Usage Examples

```python
import torch
import fish_scales_ops as fso

# 1. Dense MXFP8 / Block-FP8 Linear + Fused Quantized Output
x = torch.randn(64, 2560, dtype=torch.bfloat16, device="cuda")
w = torch.randn(4096, 2560, dtype=torch.bfloat16, device="cuda")
bias = torch.randn(4096, dtype=torch.bfloat16, device="cuda")
fmt = "mxfp8" if fso.dense.supported("mxfp8") else "bsfp8"
dw = fso.dense.prepare_weight(w, format=fmt)
torch.cuda.current_stream().synchronize()  # Finish weight preparation once, before serving.
y = fso.dense.linear(x, dw, bias=bias, activation="gelu_erf")
if fmt == "mxfp8":
    yq, sy = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")
```

With programmatic dependent launch (PDL), MXFP8 GEMM can prefetch weights early. Finish writing the weights and scales before the first call and keep them immutable. For `fso.compat.linear_mxfp8`, pass 16-byte-aligned inputs and keep the packed scale layout returned by `fso.compat.quantize_1x32_fp8`.

The following snippets use your own model tensors. The communication example requires two ranks. Pick the sections for your hardware.

```python
# 2. Grouped MoE with BF16 expert weights on Blackwell
# On Hopper use FP8 weights, format="bsfp8" and FP32 block scales sw13 and sw2.
experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")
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

The [experimental `MoeEP2` context for two RTX 5090s](bench/README.md#moe-p2p-5090) pairs a PCIe AllGather with FSO ReduceScatter. Build its shared library separately and pass it to `MoeEP2`, or select `fso-p2p` in the benchmark. Default communication stays unchanged on every GPU.

---

### MXFP4A8 (W4A8) on B300 and RTX 5090

`format="mxfp4"` uses packed E2M1 weights and MXFP8 activations. BF16 inputs are quantized at runtime. Both preparation functions preserve checkpoint values while rearranging the data for the target architecture. Rebuild the complete AOT library and run one eager call at the same shape before CUDA Graph capture.

- Use CUDA `uint8` tensors for packed weights and scales. The low nibble stores the even column, the high nibble the odd column. Each 32-element group along K has one UE8M0 byte `b` representing `2**(b - 127)`. Preparation rejects `255`.
- Dense expects `w` of shape `[N,K/2]` and `sw` of shape `[N,K/32]`. K must be a positive multiple of 128. `linear` accepts 12352 output columns directly. `linear_quantized` requires N divisible by 128, so zero-pad weights and scales to 12416 rows before preparation for that case.
- MoE expects `w13` of shape `[E,2I,H/2]` in gate-then-up order, `w2` of shape `[E,H,I/2]` and scales `sw13` and `sw2` of shapes `[E,2I,H/32]` and `[E,H,I/32]`. H and I must be positive multiples of 128. Route weights apply after FC2. Use `-1` to skip a slot. Fused shared experts (`fso.moe_shared`) require SM100/103. On these GPUs, `fso.moe_shared.layer` skips `int32` and `int64` IDs outside `[0, E)` for both MXFP4 and MXFP8. E counts only routed experts.

```python
import fish_scales_ops as fso

dw = fso.dense.prepare_weight(w, format="mxfp4", scale=sw)
y = fso.dense.linear(x_bf16, dw, bias=bias)
xq, sx = fso.dense.quantize_activation(x_bf16)
y_prequant = fso.dense.linear(xq, dw, x_scale=sx, bias=bias)
if dw.out_features % 128 == 0:
    yq, sy = fso.dense.linear_quantized(xq, dw, x_scale=sx)

ex = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
out = fso.moe.layer(hidden_bf16, ex, topk_ids, topk_w)
```

Run the checkpoint, numerical parity, and graph replay tests on the target GPU.

```bash
PYTHONPATH=python:. python -m pytest -q tests/cpu/test_dense_mxfp4_checkpoint.py \
    tests/gpu/test_dense_mxfp4a8_sm100.py tests/gpu/test_moe_mxfp4_min_scale_sm100.py \
    tests/gpu/test_moe_mxfp4a8.py tests/gpu/test_sm120_mxfp4a8.py
```

Run the SM100/103 shared-expert suite and the optional [#15 two-stream routed MoE stress test](tests/gpu/test_moe_mxfp4_issue15.py) separately. [Synchronize streams](#legal-input--concurrency-specification) that reuse the same scratch buffer.

On SM100/103, the fused MXFP8 and MXFP4A8 expert kernel assigns FC1 work only to running thread blocks. Rebuild the SM100 AOT library before using a CUDA green context. The 32-SM regression runs in a subprocess with a timeout.

```bash
PYTHONPATH=python:. python -m pytest -q tests/cpu/test_moe_shared_ids.py tests/gpu/test_moe_shared_sm100.py
PYTHONPATH=python:. python -m pytest -q tests/gpu/test_sm100_moe_green.py
FSO_MXFP4_STRESS=1 PYTHONPATH=python:. python -m pytest -q tests/gpu/test_moe_mxfp4_issue15.py
```

## Legal Input & Concurrency Specification

- `K == 0` is handled consistently across dense entrypoints (evaluating epilogues on zero matmul output).
- `quantize_1x32*` uses IEEE `maxNum` for block amax: finite + `NaN` blocks preserve the `NaN` element (`0x7F`) in the quantized FP8 output, while `±Inf` saturates to max finite FP8 (`±448 × 2^127`).
- Per-device scratch pools (`_core/buffers.py`, `_core/workspace.py`) target single-stream sequential and CUDA Graph execution (synchronize externally before launching concurrent ops on separate streams on the same device).
- On `sm_120a`, different K partitions can change FP32 reduction order. Set `FSO_DISABLE_STREAMK=1` before starting Python to disable Stream-K. The one-wave tile selection for prequantized MXFP8 remains active.
- **SM120 shared-expert CUDA Graph pre-capture requirement**: `fso.compat.moe_block_mxfp8_sm120` runs the shared expert on a lazily created per-device side stream (`DeviceContext.get_side_stream()`) when `overlap_shared=True` (the default unless `FSO_MOE_BLOCK_OVERLAP=0`). Because CUDA forbids creating a new stream inside an active CUDA Graph capture, callers using `overlap_shared=True` MUST execute one eager warmup call before graph capture (or pass `overlap_shared=False` / set `FSO_MOE_BLOCK_OVERLAP=0`).

---

## License

Licensed under the **Apache License 2.0** (see root [LICENSE](LICENSE) and `python/pyproject.toml`). Vendored SM100 base templates under `kernels/sm100/_vendor/flashinfer_sm100_blockscaled/` are Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES and retain their upstream **BSD-3-Clause** `LICENSE` (reproduced in root [LICENSE](LICENSE) and bundled into binary distributions) and `TRIM.diff`.
