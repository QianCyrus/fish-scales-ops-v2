# fish-scales-ops (V2)

[English](README.md) | [简体中文](README_zh.md) | [Benchmark Guide & Results](bench/README.md)

**Pure CuTe-DSL + Offline CPU-Only AOT + TVM-FFI + Pure-Python `torch.library`** GPU kernel library (branch `V2`) covering NVIDIA Hopper (**H200 `sm_90a`**) and NVIDIA Blackwell (**B200 / B300 `sm_100f` / `sm_103a`** and **RTX 5090 `sm_120a`**).

**fish-scales-ops V2** delivers **100% `0.3.0` public API & contract parity** (59 `torch.ops` schemas, 85 function signatures, `torch.compile(fullgraph=True)`, and first-call CUDA Graph capture safety) while eliminating C++ CUDA extensions, eliminating runtime NVRTC/JIT compilation, enforcing **zero dead or Pareto-dominated cubins** across all **269** shipped kernels, and keeping `import fish_scales_ops` completely free of `cutlass` and `tvm_ffi` imports.

---

## Key Features

- **Zero Runtime JIT & Zero C++ Extensions**: All **269** Pareto-optimal GPU kernels are authored in pure Python **CuTe-DSL** and compiled offline on CPU (`CUDA_VISIBLE_DEVICES=""`) via isolated `spawn` workers into architecture-specific shared libraries (`libfso_kernels_sm90a.so`, `libfso_kernels_sm100.so`, `libfso_kernels_sm120a.so`) using **TVM-FFI**.
- **Clean, Instant Import & First-Call CUDA Graph Capture**: `import fish_scales_ops` imports neither `cutlass` nor `tvm_ffi` and emits zero `DeprecationWarning`s. Kernels are lazily loaded per device via `dlopen` + `tvm_ffi.load_module` (`ArchDispatcher`) on first call and are safe for direct first-call CUDA Graph capture without eager warmup (`35.5×` faster cold-start capture on H200; `~0.62 s` vs `30–40 s` cold JIT on B300).
- **Modular `_ops` & Parameterized Pareto Multi-Regime Routing**: Architecture-specific dispatch lives cleanly under `_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py`, with regime thresholds, tile selection, PDL flags, and batch-invariance policies externalized into schema-validated JSON tables (`tuned/{sm90a,sm100,sm120a}.json`) rather than opaque C++ heuristics.
- **7-Gate Automated CI & Independent KDA Adversarial Audits**: Every compiled kernel is audited directly from its embedded `.o` CUDA ELF (`STACK=0, LOCAL=0, REG<=cap`, pairwise cubin SHA256 uniqueness, `sm_90a` SASS stage-release checks, and **Gate 7 static manifest reachability ensuring zero dead cubins**) and verified against pure FP64 references, OOD/extreme inputs, and post-timing in-place mutated CUDA Graph replays (modeled after [NVlabs/kda](https://github.com/NVlabs/kda)).

---

## Project Architecture Design

![fish-scales-ops Architecture](docs/architecture.png)

### Why This Architecture? (Design Principles)

Traditional multi-arch GPU kernel libraries suffer from three chronic engineering bottlenecks: (1) combinatorial C++ template compile times and toolchain coupling, (2) 20–40 s cold-start NVRTC/JIT stalls on production serving nodes, and (3) opaque heuristic routing entangled with low-level kernel code. **fish-scales-ops V2** solves all three by enforcing a strict **4-layer separation** between **offline build-time compilation**, **runtime FFI loading**, **data-driven dispatch**, and **frozen user API contracts**:

```mermaid
flowchart TB
    subgraph L1["Layer 1: Public Python API & Frozen 0.3.0 Contract (python/fish_scales_ops/)"]
        API["fso.dense | fso.moe | fso.attention | fso.compat | fso.comm (lazy) | fso.gemm (deprecated alias)"]
    end

    subgraph L2["Layer 2: Pure-Python torch.library Ops & Parameterized Hybrid Routing"]
        REG["_ops/register.py (59 op schemas, 85 sigs, FakeTensor / torch.compile fullgraph=True)"]
        OPS["_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py"]
        CORE["_core/{buffers,config,device_ctx,fast_divmod,loader,routing,workspace}.py"]
        TUNED["tuned/{sm90a,sm100,sm120a}.json (Schema-Validated Offline Policy Tables)"]
    end

    subgraph L3["Layer 3: Lazy Multi-Arch TVM-FFI Runtime Loader (Zero Runtime JIT)"]
        LOADER["_core/loader.py (dlopen libcute_dsl_runtime.so RTLD_GLOBAL + tvm_ffi.load_module)"]
        SO90["_lib/libfso_kernels_sm90a.so (117 AOT Kernels)"]
        SO100["_lib/libfso_kernels_sm100.so (77 AOT Kernels)"]
        SO120["_lib/libfso_kernels_sm120a.so (75 AOT Kernels)"]
    end

    subgraph L4["Layer 4: Pure CuTe-DSL Kernels & Offline CPU-Only AOT Build Chain (269 Total)"]
        COMMON["kernels/common/ (quant_math, epilogue, mma_sm120, sync)"]
        K90["kernels/sm90/ — H200 sm_90a (117 Kernels, strictly isolated)"]
        K100["kernels/sm100/ — B200/B300 sm_100f/sm_103a (77 Kernels)"]
        K120["kernels/sm120/ — RTX 5090 sm_120a (75 Kernels)"]
        BUILD["build/aot_build.py + build/gates.py (7 Automated CI Gates)"]
    end

    API --> REG --> OPS --> CORE --> LOADER
    TUNED --> OPS
    LOADER --> SO90
    LOADER --> SO100
    LOADER --> SO120
    K90 --> BUILD --> SO90
    COMMON --> K100 --> BUILD --> SO100
    COMMON --> K120 --> BUILD --> SO120
```

### Runtime Request & Lazy Loading Lifecycle

1. **Import Phase (`import fish_scales_ops as fso`)**:
   - Registers all 59 `torch.library` op schemas and 5 `FakeTensor` meta kernels purely on CPU without touching CUDA, `cutlass`, or `tvm_ffi`.
   - `fso.comm` is lazily resolved via module `__getattr__` so single-GPU users pay zero multi-GPU setup cost.
2. **First Call / Direct CUDA Graph Capture (`fso.dense.linear(...)` or `fso.moe.layer(...)`)**:
   - `ArchDispatcher` inspects `tensor.device` (`sm_90`, `sm_100`/`sm_103`, or `sm_120`) and resolves a per-device `DeviceContext` (SM count, L2 cache size, tuned JSON policy, and pre-allocated capture-safe scratch buffers).
   - `_core/loader.py` lazily `dlopen`s the bundled `libcute_dsl_runtime.so` (`RTLD_GLOBAL`) and loads `libfso_kernels_<arch>.so` once via `tvm_ffi.load_module` (cached per arch; zero runtime compilation).
   - `_core/buffers.py` and `_core/workspace.py` serve stable per-device scratch buffers so first-call CUDA Graph capture never triggers host-device syncs or dangling replay pointers.
3. **Pareto Multi-Regime Routing (`_ops/<family>/<arch>.py` + `tuned/<arch>.json`)**:
   - Inference shapes span incompatible hardware regimes where one monolithic kernel forfeits 2–4× performance. Each arch therefore ships only a **minimal Pareto-optimal kernel frontier**:
     - **Decode (`M <= 64`, memory-bound)**: Swap-AB with in-cluster DSMEM Split-K (`sm_90a` / `sm_100f`) or warp-specialized small-M / single-launch `32×64` (`sm_120a`).
     - **Mid-`M` (1-wave occupancy)**: 1-SM / 2-SM single-wave tiles (`128×64`, `128×128`, `256×128`, `256×256_st`) with double-buffered `cp.async` 0-bank-conflict swizzled `sRes` residual prefetching and fused Quant-Out (`linear_quantized`).
     - **Large-`M` Prefill (compute-bound)**: Persistent CLC / `TWO_SETS` TMA+WGMMA / Hybrid Stream-K tiles chasing peak Dual-Clock MFU.
   - **Zero Dead or Legacy Baseline Cubins (Gate 7)**: Every kernel in `build/manifest*.py` must be statically reachable from live `_ops/` dispatch code; dominated or legacy baseline cubins are pruned and forbidden by **Gate 7 (`gate_manifest_reachability`)**.
4. **Offline Build vs Runtime Separation**:
   - `nvidia-cutlass-dsl` (`cutlass.cute`) is strictly a **build-time** dependency invoked only by `CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py`.
   - Every kernel compiles in an isolated `spawn` subprocess (`max_tasks_per_child=1`, private dump/cache dir, SHA256 source+manifest cache) so CUTLASS global caches never cross-contaminate cubins.

---

## Operator Catalog (5 Families, 269 Pareto-Optimal AOT Kernels)

### 1. Operator Families & Public Python APIs

| Family | Public API Surface (`python/fish_scales_ops/`) | Supported Formats & Fusions | Arch Coverage (`sm_90a` / `sm_100f` / `sm_120a`) | Kernel Breakdown |
|---|---|---|---|---|
| **1. Quantization** (`quant`) | `fso.dense.quantize_activation`, `fso.compat.{quantize_1x32_fp8, quantize_1x128_fp8[_packed], quantize_128x128_fp8, silu_chunk_mul_quantize_1x32[_grouped][_out]_fp8, quantize_1x32_grouped_gather[_out]_fp8, repack_fp8_{act,wgt}_scales}` | `1×32` MXFP8 (UE8M0), `1×128` & `128×128` Block-FP8, fused SwiGLU (`silu_chunk_mul_quantize`), grouped/sorted MoE gather-quant, `128×4` atom / per-row scale repacking | `8` / `14` / `10` (**32 kernels**) | Vectorized packed / narrow / wide / grouped / sorted quantizers (`q128×128` `4.63×` on 5090, `9.10×` on B300) |
| **2. Dense GEMM** (`dense`) | `fso.dense.{prepare_weight, linear, linear_quantized, activation_contract, supported, describe}`, `fso.compat.{linear_mxfp8, linear_fp8, linear_qx, linear_bf16}` | `MXFP8` (`e4m3×e4m3`, UE8M0), `Block-FP8` (`1×128 × 128×128`), `BF16`; fused `bias`, `residual`, `gelu_erf`, `silu`, and fused output MXFP8 quantization (`linear_quantized`); `K==0` & misaligned-residual safety | `78` / `44` / `20` (**142 kernels**) | **sm_90a**: `TWO_SETS` TMA+WGMMA + Swap-AB + DSMEM Split-K; **sm_100f**: `tcgen05` UMMA 1-wave/CLC Peak + double-buffered `cp.async` `sRes` + 1-WG Quant-Out + Swap-AB Split-K (`s2/s4`); **sm_120a**: `QMMA.SF` Hybrid Stream-K + single-launch `32×64` + Small-M + Split-K + BSFP8/BF16 |
| **3. Grouped MoE** (`moe`) | `fso.moe.{prepare_experts, layer, transient_bytes, supported, describe}`, `fso.compat.{moe_router_topk, moe_topk_from_logits, moe_build_routing[_compact], moe_build_sorted, moe_combine[_sorted], moe_layer_*, linear_{fp8,mxfp8}_grouped_{masked,contiguous,compact}[_swiglu|_combine]}` | Top-K routing (`f32`/`bf16`), compact/sorted/slot-tile dispatch, masked `-1` padded bucket & EP=2 remote-expert skipping, fused FC1+SwiGLU+Quant, fused FC1+FC2 (`sm_100f`), fused FC2+Combine, `FSO_BATCH_INVARIANT=1` (`sm_90a`) | `31` (`11` glue + `20` WGMMA) / `19` / `28` (**78 kernels**) | **sm_90a**: 5 WGMMA families (`Cluster 2×1×1` Split-Gate/Up, 2-WG SwiGLU, masked); **sm_100f**: 8-CTA DSMEM cluster routing, 7-Warp Fused FC1+FC2 (224-thread `mSched` reset), Slot Decode, `128×{128,192,256}` Prefill; **sm_120a**: 8-CTA cluster routing, WS 3D-TMA decode/prefill/masked/compact |
| **4. MXFP8 Flash Attention** (`attention`) | `fso.attention.{flash_attn_fwd, mxfp8_fwd, mxfp8_paged_prefill_fwd, plan_paged_prefill, mxfp8_decode_paged_fwd, plan_decode_paged, pre_quantize_{q,k,v}, quantize_{q_ragged,q_grouped,kv_to_paged}, compute_{k,v}_chan_scale}` | Head dims `D ∈ {32, 64, 128, 256}`, causal / non-causal, GQA (`Hq/Hkv > 16` supported), ragged paged prefill & paged KV-cache decode (Split-KV), unfolded softmax (`R2-C1` safe), `0x7F` KV-tail V sanitizer, `softmax_scale==0.0` safe; clean SDPA/refusal on non-`sm_120` | `0` / `0` / `12` (**12 kernels**) | Contiguous prefill (`D=32..256`), ragged paged prefill (`D=32..256`), paged decode (`D=32..256`, Fat-CTA & Split-KV) |
| **5. PCIe Gen5 P2P Collectives** (`comm`, lazy) | `fso.comm.{prepare, workspace_bytes, supported, describe, all_reduce, reduce_scatter, moe_experts, moe_combine_reduce}` | 2-GPU PCIe Gen5 P2P (`PHB` / `Exclusive_Process`-safe, CUDA Graph compatible), zero-atomic push/pull, optional fused `residual + RMSNorm`, fused `moe_combine + P2P all_reduce` (bit-exact across ranks) | `0` / `0` / `5` (**5 kernels**) | `p2p_selftest`, `p2p_allreduce`, `p2p_allreduce_rmsnorm`, `moe_combine_p2p`, `moe_combine_p2p_rmsnorm` |

### 2. Per-Architecture AOT Shared Libraries

| Target GPU | Build Arch | Shared Library | AOT Kernels | Families Included | Binary Verification |
|---|---|---|---:|---|---|
| **H200** (`sm_90`) | `sm_90a` | `libfso_kernels_sm90a.so` | **117** | Quant (8), MoE Glue (11), Dense (78), MoE WGMMA (20) | `117/117` `STACK=0, LOCAL=0, UNWAITED=0`, `0` unreachable |
| **B200 / B300** (`sm_100` / `sm_103`) | `sm_100f` / `sm_103a` | `libfso_kernels_sm100.so` | **77** | Quant (14), Dense (44), MoE (19) | `77/77` `STACK=0, LOCAL=0`, `0` unreachable |
| **RTX 5090** (`sm_120`) | `sm_120a` | `libfso_kernels_sm120a.so` | **75** | Quant (10), Dense (20), MoE (28), Attention (12), P2P Comm (5) | `75/75` `STACK=0, LOCAL=0`, `0` unreachable |
| **Total** | — | 3 `.so` Libraries | **269** | All 5 Op Families | **269 / 269 cubins pass all 7 CI gates** |

---

## Verified Performance Highlights

> Full methodology, hardware ceilings, Cold-Copy Floors, Issue `#6` / `#12` / `#13` breakdowns, and benchmark commands are documented in **[bench/README.md](bench/README.md)** ([中文版](bench/README_zh.md)).

All memory-bound metrics use strict **Cold-L2 buffer rotation** (`>= 2×..5×` L2) inside CUDA Graphs with live SM clock telemetry and post-timing in-place OOD mutation replay verification.

### NVIDIA H200 SXM5 (`sm_90a`, 4.80 TB/s HBM3e, 4.145 TB/s Cold-Copy Floor, 1,979 TF FP8)
Full Stage H4 sign-off (`31/31` frozen contracts, `74/74` arch-matrix match) in [docs/h4_sm90_report.md](docs/h4_sm90_report.md) & [docs/hack-audit-sm90.md](docs/hack-audit-sm90.md):

| Suite / Domain | Comparison vs `0.3.0` | Highlight Measurements |
|---|---|---|
| **MoE End-to-End (All 9 Official Suites, 139 cells)** | **129 / 139 wins (`92.8%`)**, **`-3.27%` geomean** (9/9 suites win) | `fso_30a3 M=64`: **`3,978.5 GB/s` (96.0% Copy-Floor MBU)**; `M=8192`: **`662.4 TF`** (`-11.4%`) |
| **Dense (`dense_A` / `dense_B` / `dense_C`)** | `63/95`, `24/34`, `71/102` wins (`-1.94%..-3.51%` med) | `cubic_4096`: **`1,397 TFLOPS` (`70.6%` MFU)**; `dense_A`: **`3.17 TB/s`** (`76.4%` CF-MBU) |
| **Quant & MoE Glue (60 micro-shapes)** | **`1.04×`** geomean | `moe_topk` **`1.224×–1.613×`**, `silu_chunk_mul_quantize_1x128_sorted` **`1.036×–1.212×`** |
| **Cold-Start & Serving CUDA-Graph Capture** | **Zero Runtime JIT** | 12-bucket Dense capture: **`0.75 s`** vs `26.61 s` (**`35.5×`**); 12-bucket MoE: **`0.90 s`** vs `3.07 s` (**`3.41×`**) |

### NVIDIA GeForce RTX 5090 (`sm_120a`, 1,792 GB/s GDDR7, 1,515.1 GB/s Cold-Copy Floor, 838 TF MXFP8)

| Workload / Suite | Comparison vs `0.3.0` | Highlight Measurements |
|---|---|---|
| **Issue #6: 2× RTX 5090 PCIe Gen5 P2P (`fso.comm`, `M=1..64`)** | **`2.45×–3.33×` faster** than `0.3.0` NCCL | Fused `combine + all-reduce` delta: **`+1.79 µs`** (`M=1`, target `≤8`), **`+2.25 µs`** (`M=8`), **`+4.04 µs`** (`M=32`), **`+6.50 µs`** (`M=64`); bit-exact, `0` atomics, **`50.1 GB/s`** BusBW (`90.2%` PCIe Gen5 ceiling) |
| **Issue #6: Qwen3.5-35B-A3B Family C EP=2 (`E_local=128`)** | **10 / 10 EP=2 wins (`1.06×–1.11×`)** | `M=32`: **`144.91 µs` (`1,693 GB/s` = 94.5% GDDR7 spec, `1.11×`)**; `M=8192`: **`326.7 TF` (`1.06×`)** |
| **Issue #12: TP2 LLM Projections & 48L Decode (`M=1, 32`)** | **All `M=32` rows win `1.05×–1.21×`**; **`M=1` `bf16 x` `1.08×`** | `qkv_tp2 M=32`: **`6.16 µs` (`1.21×`)**; `o_tp2 M=32`: **`6.18 µs` (`1.21×`)**; 48L `M=32`: **`592.6 µs` (`1.21×`, `-38.6%` vs cuBLAS)**; `decode_bf16x_16x2560x4096`: **`9.94 µs` (`1.10×`)** |
| **MXFP8 Attention (Prefill / Paged Prefill / Paged Decode)** | **1.02×–1.82×** (Prefill), **1.05×–2.80×** (Decode) | `decode B=1 KV=4096 D=256`: **`16.82 µs` (`2.80×`)**; `paged_prefill D=128`: **`371.7 TF` (`1.82×`)**; `prefill D=256`: **`384.9 TF` (`1.38×`)** |
| **Quantization (`q128×128`)** | **`4.63×` faster** vs `0.3.0` | `q128x128 [16384×4096]`: **`177.5 µs` (`1,135 GB/s`)** vs `820.9 µs` (`245 GB/s`) |

### NVIDIA B300 SXM6 AC (`sm_103`, 8.0 TB/s HBM3e, 6.33 TB/s Cold-Copy Floor, 4,927.3 TF FP8)

| Workload Family | Comparison vs `0.3.0` / `cuBLAS` | Highlight Measurements |
|---|---|---|
| **Issue #13: Family B Uniform (`E=128, M=1..8192`)** | **10 / 13 wins (`1.02×–1.09×`)** | `M=64`: **`97.78 µs` (`6,032 GB/s` = 95.3% Copy-Floor MBU, `1.04×`)**; `M=1280`: **`144.57 µs` (`1.09×`)**; `M=2048`: **`176.49 µs` (`876.1 TF`, `1.07×`)** |
| **Issue #13: Skewed Zipf, Padded, `B_ep2` & Family C** | **Zipf 6/7 (`1.02×–1.10×`)**, **`B_ep2 M=1024` `1.25×`**, **Fam C `1.02×–1.07×`** | `B_ep2 M=1024`: **`77.07 µs` (`502.8 TF`, `1.25×`)**; `zipf:1.2 M=1024`: **`136.96 µs` (`1.10×`)**; `padded 512\|1`: **`21.54 µs` (`+22.7%` pad vs `+35.0%`, `1.02×`)** |
| **Issue #12: 48L LLM Decode & Projections (`qkv`, `o`)** | **48L `bf16 x` `1.01×–1.05×` (`M=1,16,48,64`)**, `qkv M=2048` **`1.03×`**, `o M=48/64/8192` **`1.01×–1.03×`** | `o M=48` (`bf16 x`): **`6.16 µs` (`1.06×`)**; `o M=2048` (`2b`, 1-wave `256×256`): **`15.85 µs` (`-28.8%` vs cuBLAS)**; `48L M=1`: **`506.3 µs` (`-28.3%`)** |
| **Issue #12: Full 195-Linear Audio Tower (Single CUDA Graph)** | `M=1079` recommended **`1.02×`**, `fso_direct_bf16` **`1.01×–1.02×`** (`5/6` M's), `fso_old_chain` **`1.05×–1.06×`** | Double-buffered `cp.async` `sRes` saves `-71..-73 µs` at `M=1079`: recommended **`1,521.2 µs` (`229k`, `-21.7%` vs cuBLAS)** |
| **Quantization (`q128×128`) & Zero Cold-Start JIT** | **`9.10×`**, **Zero Runtime JIT** | `q128x128 [16384×4096]`: **`107.7 µs` (`1,869 GB/s`)**; first `dense.linear`: **`617.5 ms`** vs `0.3.0` ~30–40 s cold JIT |

---

## Software Engineering & Maintainability Management

Maintaining 269 low-level GPU kernels across three hardware generations without regressions requires treating GPU kernel engineering as disciplined systems software engineering. We enforce **6 concrete maintainability pillars**:

1. **Contract-First Compatibility (`contracts/0.3.0/` + Gates 1–2)**:
   - The complete `0.3.0` public API surface (59 `torch.ops` schemas, 85 function signatures, `__all__` lists, 5 `FakeTensor` registrations, env vars, and per-arch support matrices) is frozen as machine-checked JSON/text snapshots under `contracts/0.3.0/`.
   - Any unintended schema drift, missing keyword argument, or broken deprecation warning immediately fails **Gates 1–2** on CPU before a GPU is ever touched.
2. **Orthogonal Family × Architecture Modularity & Physical Isolation**:
   - Runtime dispatch is decomposed strictly along `(family, arch)`: `_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py`. Shared concerns (lazy TVM-FFI loading, capture-safe scratch buffers, `DeviceContext`, fast divmod, JSON routing) live once in `_core/` — eliminating copy-pasted boilerplate.
   - Kernel sources mirror the same boundary under `kernels/{common,sm90,sm100,sm120}/`. Crucially, **`kernels/sm90/` is strictly isolated from Blackwell (`sm_100`/`sm_120`)**, ensuring Hopper production code can never be accidentally broken by Blackwell optimizations.
3. **Configuration-Driven Policies Over Hardcoded Heuristics (`tuned/` + `spec/` + Gate 4)**:
   - Tile cutoffs, Split-K/Stream-K regimes, PDL switches, and batch-invariance knobs are externalized into human-readable JSON tables (`tuned/{sm90a,sm100,sm120a}.json`) validated against `spec/tuning_schema.py` by **Gate 4**.
   - Activation enum codes are single-sourced from `spec/quant_contract.py` and auto-generated into `python/fish_scales_ops/include/fso/activation_contract.h`, eliminating Python/C enum drift.
4. **Reproducible, Isolated CPU-Only Offline AOT Builds (`build/aot_build.py` + Gate 3)**:
   - Builds require **zero GPU** (`CUDA_VISIBLE_DEVICES=""`). Each kernel compiles in a fresh `spawn` subprocess (`max_tasks_per_child=1`) with isolated dump/cache directories and SHA256 content hashing across kernel sources, manifests, and specs.
   - **Gate 3** enforces `python3 -W error::DeprecationWarning -c 'import fish_scales_ops'` with zero `cutlass`, zero `tvm_ffi`, and zero CUDA initialization on import.
5. **7-Gate Automated CI & Zero-Dead-Cubin Enforcement (`build/gates.py`)**:
   - **Gate 1 (Contract Snapshot)** → **Gate 2 (Frozen `test_public_surface.py`)** → **Gate 3 (Clean Import)** → **Gate 4 (Tuning JSON Schema)** → **Gate 5 (Host Routing AST Lint)** → **Gate 6 (Embedded `.o` ELF `cuobjdump -res-usage`: `STACK=0, LOCAL=0, REG<=cap` across all 269 cubins, pairwise cubin SHA256 uniqueness, and `sm_90a` SASS `UNWAITED=0` stage-release check)** → **Gate 7 (Manifest Reachability: 0 dead / unrouted cubins)**.
   - Gate 7 prevents silent manifest bloat: any kernel pruned from routing must also be pruned from its manifest, keeping binary size lean and every shipped cubin accountable.
6. **Independent KDA Adversarial Audits, Hardened Pytest & Provenance Hygiene**:
   - Modeled after [NVlabs/kda](https://github.com/NVlabs/kda), independent adversarial audits ([docs/hack-audit.md](docs/hack-audit.md), [docs/hack-audit-sm100.md](docs/hack-audit-sm100.md), [docs/hack-audit-sm90.md](docs/hack-audit-sm90.md)) probe every family with pure FP64 references, `0x7F` KV-tail poisoning, `softmax_scale==0.0`, `K==0`, misaligned residuals, 1,000-call TMA leak checks, and post-timing OOD CUDA Graph mutation replays.
   - All 7 confirmed defects were permanently encoded into regression tests under `tests/{cpu,quant,dense,moe,attention,comm}/` (enforcing `max_row_rel_l2`, `assert_dequant_fp64_close`, and subprocess `0.3.0` parity via `tests/utils/subproc_030.py`).
   - Vendored templates retain upstream `LICENSE`, `MANIFEST.md5`, and explicit `TRIM.diff`; experimental scratch artifacts stay strictly gitignored under `temp/`.

---

## Quick Start

### 1. Prerequisites

- **Runtime**: Python `>= 3.10`, CUDA `13.0+`, PyTorch `>= 2.11`, `apache-tvm-ffi >= 0.1.11`
- **Build-time only (AOT compilation)**: `nvidia-cutlass-dsl` (never imported at runtime) + CUDA toolkit (`cuobjdump` for Gate 6)

### 2. Offline CPU-Only AOT Build & 7-Gate Verification

```bash
# Build for H200 (sm_90a — 117 kernels)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_90a --jobs 16

# Build for B200 / B300 (sm_100f — 77 kernels)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_100f --jobs 12

# Build for RTX 5090 (sm_120a — 75 kernels)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_120a --jobs 16

# Verify all 7 static, contract, import, AST, ELF binary, and zero-dead-cubin gates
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

### Dense MXFP8 / Block-FP8 Linear (`fso.dense`)

```python
import torch
import fish_scales_ops as fso

x = torch.randn(64, 2560, dtype=torch.bfloat16, device="cuda")
w = torch.randn(4096, 2560, dtype=torch.bfloat16, device="cuda")
bias = torch.randn(4096, dtype=torch.bfloat16, device="cuda")

dw = fso.dense.prepare_weight(w, format="mxfp8")  # use format="bsfp8" on sm_90
y = fso.dense.linear(x, dw, bias=bias, activation="gelu_erf")

# Fused GEMM + activation + MXFP8 output quantization (sm_100 / sm_120)
yq, sy = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")
```

### Grouped MoE Layer (`fso.moe`)

```python
import torch
import fish_scales_ops as fso

M, E, H, I, topk = 64, 128, 2048, 768, 8
x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda")
w13 = torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device="cuda")
w2 = torch.randn(E, H, I, dtype=torch.bfloat16, device="cuda")
logits = torch.randn(M, E, dtype=torch.bfloat16, device="cuda")

experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")  # use format="bsfp8" on sm_90
topk_ids, topk_w = fso.moe.router_topk(logits, topk=topk, renormalize=True)
out = fso.moe.layer(x, experts, topk_ids, topk_w)
```

### MXFP8 Flash Attention (`fso.attention`, `sm_120a`) & 2-GPU P2P Comm (`fso.comm`, `sm_120a`)

```python
# Attention (sm_120a)
out = fso.attention.mxfp8_fwd(q, k, v, causal=True)

# 2-GPU PCIe Gen5 P2P Collectives (sm_120a)
comm = fso.comm.prepare(world_size=2, rank=rank, max_tokens=4096, hidden=2048)
y = fso.comm.all_reduce(x, comm, residual=res, norm_weight=gamma)
```

---

## Legal Input & Concurrency Specification

- `K == 0` is handled consistently across dense entrypoints (evaluating epilogues on zero matmul output).
- `quantize_1x32*` uses IEEE `maxNum` for block amax: finite + `NaN` blocks preserve the `NaN` element (`0x7F`) in the quantized FP8 output, while `±Inf` saturates to max finite FP8 (`±448 × 2^127`).
- Per-device scratch pools (`_core/buffers.py`, `_core/workspace.py`) target single-stream sequential and CUDA Graph execution (synchronize externally before launching concurrent ops on separate streams on the same device).
- On `sm_120a`, Hybrid Stream-K `linear` and pure Data-Parallel `linear_quantized` may differ slightly by FP32 split reduction order (`rel_l2 <= 1.5e-4`); set `FSO_DISABLE_STREAMK=1` for bit-exact DP parity.

---

## File Directory Hierarchy

```text
.
├── build/                                   # Offline CPU-only AOT compilation & 7-gate verification
│   ├── aot_build.py                         #   Isolated spawn-worker CuTe-DSL -> .o/.cubin -> .so linker + hash cache
│   ├── gates.py                             #   7 automated CI gates (contract, surface, clean import, tuned, AST, ELF, reachability)
│   ├── manifest.py                          #   Aggregates sm_120a manifests (75 kernels)
│   ├── manifest_{dense,moe,attn,comm}.py    #   Per-family sm_120a KernelSpec & fake-arg factories
│   ├── manifest_sm100.py                    #   B200/B300 sm_100f/sm_103a manifest (77 kernels)
│   └── manifest_sm90.py                     #   H200 sm_90a manifest (117 kernels)
│
├── kernels/                                 # Pure Python CuTe-DSL GPU kernel sources (build-time only)
│   ├── common/                              #   Shared CuTe-DSL primitives (quant_math, epilogue, mma_sm120, sync)
│   ├── sm90/                                #   H200 sm_90a (117 kernels, strictly isolated from Blackwell)
│   │   ├── common.py                        #     WGMMA / TMA / DSMEM helpers & stage-release primitives
│   │   ├── quant.py                         #     1×128 & 128×128 FP8 quantization & sorted gather
│   │   ├── dense_gemm.py                    #     TWO_SETS TMA+WGMMA, Swap-AB, in-cluster DSMEM Split-K
│   │   ├── moe_glue.py                      #     Router topk, compact/sorted routing, combine
│   │   └── moe_gemm.py                      #     5 grouped WGMMA families (2×1×1 Split-Gate/Up, 2-WG SwiGLU, masked)
│   ├── sm100/                               #   B200/B300 sm_100f/sm_103a (77 kernels)
│   │   ├── quant.py                         #     MXFP8/BSFP8 quantizers & 128×4 atom scale repacking
│   │   ├── bs_gemm.py                       #     tcgen05 UMMA Peak GEMM (double-buffered cp.async sRes) & Fused Quant-Out
│   │   ├── smallm_gemm.py                   #     Swap-AB DSMEM Split-K (s2/s4) & Persistent decode kernels
│   │   ├── epi_math_f32x2.py                #     Vectorized f32x2 GELU / bias / BF16 unpack epilogue math
│   │   ├── moe_glue_sm100.py                #     8-CTA DSMEM cluster routing, slot-tile builder, zero-SMEM combine
│   │   ├── moe.py                           #     7-Warp Fused FC1+FC2, Slot Decode, and 128×{128,192,256} Prefill MoE
│   │   └── _vendor/flashinfer_sm100_blockscaled/  # Apache-2.0 vendored SM100 base templates + TRIM.diff
│   └── sm120/                               #   RTX 5090 sm_120a (75 kernels)
│       ├── quant.py                         #     1×32 / 1×128 / 128×128 quantizers & UE8M0 repacking
│       ├── dense_{mxfp8,bsfp8,smallm}.py    #     QMMA.SF Hybrid Stream-K, 32×64 small-M, Split-K, BSFP8/BF16 GEMMs
│       ├── moe_{glue,grouped}.py            #     8-CTA cluster routing + WS 3D-TMA decode/prefill/masked/compact MoE
│       ├── attn_{prefill,paged_prefill,decode_paged}.py  # D=32..256 MXFP8 Flash Attention (unfolded softmax + V-tail sanitizer)
│       └── comm_p2p.py                      #     PCIe Gen5 P2P all_reduce, reduce_scatter, fused moe_combine_p2p[_rmsnorm]
│
├── python/fish_scales_ops/                  # Runtime Python package (zero cutlass / zero JIT)
│   ├── __init__.py                          #   Public package root (lazy fso.comm, clean import)
│   ├── _arch.py, _env.py, _build_info.py    #   SM capability probing, env knobs, build metadata
│   ├── _core/                               #   Shared runtime engine
│   │   ├── loader.py                        #     Lazy dlopen(libcute_dsl_runtime.so) + tvm_ffi.load_module + ArchDispatcher
│   │   ├── device_ctx.py                    #     Per-device hardware properties & cached policy handles
│   │   ├── buffers.py, workspace.py         #     CUDA-Graph-safe per-device scratch & Stream-K/MoE workspace pools
│   │   ├── routing.py, config.py            #     Parameterized hybrid router & schema-checked JSON loader
│   │   └── fast_divmod.py                   #     Host-side magic-multiplier fast divmod helpers
│   ├── _ops/                                #   Pure-Python torch.library op implementations
│   │   ├── register.py                      #     59 op schemas + 5 FakeTensor registrations (torch.compile fullgraph=True)
│   │   ├── _align.py, _*_ops.py             #     Schema-level entry shims & alignment helpers
│   │   ├── quant/{base,sm90,sm100,sm120}.py #     Modular per-arch quantization launchers
│   │   ├── dense/{base,sm90,sm100,sm120}.py #     Modular per-arch dense GEMM routers & launchers
│   │   ├── moe/{base,sm90,sm100,sm120}.py   #     Modular per-arch MoE routing, grouped GEMM & combine launchers
│   │   ├── attention/{base,sm90,sm100,sm120}.py  # MXFP8 attention dispatch & non-SM120 fallback/refusal
│   │   └── comm/{base,sm120}.py             #     2-GPU P2P comm preparation & launch
│   ├── dense/, moe/, attention/, comm/      #   High-level user-facing Python API modules
│   ├── compat/, gemm/                       #   0.3.0 backwards-compatible & deprecated alias surfaces
│   ├── _lib/                                #   (Build output, gitignored) Compiled libfso_kernels_*.so & metadata JSONs
│   └── include/fso/activation_contract.h    #   Generated C header of activation enum codes
│
├── tuned/                                   # Offline-tuned routing policy JSONs (sm90a.json, sm100.json, sm120a.json)
├── spec/                                    # Op schemas, quantization contract, and tuning JSON schema definitions
├── contracts/0.3.0/                         # Frozen 0.3.0 snapshots (schemas, sigs, arch matrices) & 31 contract tests
├── tests/                                   # Hardened modular pytest suite
│   ├── conftest.py, utils/{arch,bench,check,inputs,refs,subproc_030}.py
│   ├── cpu/                                 #   Zero-GPU unit, import hygiene, routing & schema tests
│   └── {quant,dense,moe,attention,comm}/    #   Per-family FP64/OOD/CUDA-Graph correctness & roofline perf tests
├── bench/                                   # Honest Cold-L2 MBU & Dual-Clock MFU benchmarks + bilingual bench/README{,_zh}.md
├── runs/audit/                              # Independent KDA adversarial FP64/OOD/TMA-leak/graph-mutation probes
├── tools/                                   # Contract snapshotter, cold-start benchmark, & stage verification utilities
└── docs/                                    # Architecture diagram (architecture.png), H200 H0–H4 & KDA audit reports
```

### Layer-by-Layer Ownership Summary

| Directory | Execution Phase | Responsibility | Isolation Rule |
|---|---|---|---|
| `kernels/` + `build/` | **Offline Build Only** (CPU) | CuTe-DSL kernel authoring, parallel AOT `.o`/`.so` emission, and 7-gate ELF/reachability CI | Never imported at runtime; `kernels/sm90/` strictly isolated from Blackwell |
| `python/fish_scales_ops/_core/` | **Runtime** | Lazy `dlopen` + TVM-FFI loading, per-device contexts, graph-safe scratch pools, policy loading | Zero `cutlass` imports; `tvm_ffi` loaded lazily only on first GPU launch |
| `python/fish_scales_ops/_ops/` | **Runtime** | `torch.library` schemas + per-family `{base,sm90,sm100,sm120}` Pareto routing & launch | Every manifest cubin must be reachable here (enforced by Gate 7) |
| `python/fish_scales_ops/{dense,moe,attention,comm,compat}/` | **Runtime** | Stable user-facing Python APIs & `0.3.0` backward-compatibility contracts | Frozen against `contracts/0.3.0/` (enforced by Gates 1–2) |
| `tuned/` + `spec/` | **Build & Runtime** | Schema-validated routing thresholds, tile cutoffs, and quantization/activation contracts | Validated by Gate 4; no magic numbers hidden in C++ |
| `tests/` + `contracts/` + `runs/audit/` + `bench/` | **Verification** | Hardened FP64/OOD/CUDA-Graph correctness, Cold-L2 MBU / Dual-Clock MFU perf, KDA probes | Strict `0.3.0` subprocess isolation (`subproc_030.py`) & post-timing replay checks |

---

## License

Licensed under the **Apache License 2.0** (see `python/pyproject.toml`). Vendored SM100 base templates under `kernels/sm100/_vendor/flashinfer_sm100_blockscaled/` retain their upstream Apache-2.0 `LICENSE` and `TRIM.diff`.
