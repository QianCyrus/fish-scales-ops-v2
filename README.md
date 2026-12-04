# fish-scales-ops (V2)

[English](README.md) | [简体中文](README_zh.md)

**Pure CuTe-DSL + Offline CPU-Only AOT + TVM-FFI + Pure-Python `torch.library`** GPU kernel library (branch `V2`) covering NVIDIA Hopper (**H200 `sm_90a`**) and NVIDIA Blackwell (**B200 / B300 `sm_100f` / `sm_103a`** and **RTX 5090 `sm_120a`**).

**fish-scales-ops V2** delivers **100% `0.3.0` public API & contract parity** (59 `torch.ops` schemas, 85 function signatures, `torch.compile(fullgraph=True)`, and first-call CUDA Graph capture safety) while eliminating C++ CUDA extensions, eliminating runtime NVRTC/JIT compilation, enforcing **zero dead or Pareto-dominated cubins** across all **269** shipped kernels, and keeping `import fish_scales_ops` completely free of `cutlass` and `tvm_ffi` imports.

---

## Key Features

- **Zero Runtime JIT & Zero C++ Extensions**: All **269** Pareto-optimal GPU kernels are authored in pure Python **CuTe-DSL** and compiled offline on CPU (`CUDA_VISIBLE_DEVICES=""`) via isolated `spawn` workers into architecture-specific shared libraries (`libfso_kernels_sm90a.so`, `libfso_kernels_sm100.so`, `libfso_kernels_sm120a.so`) using **TVM-FFI**.
- **Clean, Instant Import & First-Call CUDA Graph Capture**: `import fish_scales_ops` imports neither `cutlass` nor `tvm_ffi` and emits zero `DeprecationWarning`s. Kernels are lazily loaded per device via `dlopen` + `tvm_ffi.load_module` (`ArchDispatcher`) on first call and are safe for direct first-call CUDA Graph capture without eager warmup (`35.5×` faster cold-start capture on H200; `~0.62 s` vs `30–40 s` cold JIT on B300).
- **Modular `_ops` & Parameterized Pareto Multi-Regime Routing**: Architecture-specific dispatch lives cleanly under `_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py`, with regime thresholds, tile selection, PDL flags, and batch-invariance policies externalized into schema-validated JSON tables (`tuned/{sm90a,sm100,sm120a}.json`) rather than opaque C++ heuristics.
- **7-Gate Automated CI & Independent KDA Adversarial Audits**: Every compiled kernel is audited directly from its embedded `.o` CUDA ELF (`STACK=0, LOCAL=0, REG<=cap`, pairwise cubin SHA256 uniqueness, `sm_90a` SASS stage-release checks, and **Gate 7 static manifest reachability ensuring zero dead cubins**) and verified against pure FP64 references, OOD/extreme inputs, and post-timing in-place mutated CUDA Graph replays (modeled after [NVlabs/kda](https://github.com/NVlabs/kda)).

---

## Project Architecture

![fish-scales-ops Architecture](docs/architecture.png)

### 4-Layer Decoupled Architecture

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
   - Registers all 59 `torch.library` op schemas and 5 `FakeTensor` meta kernels cleanly on CPU without touching CUDA, `cutlass`, or `tvm_ffi`.
   - `fso.comm` is lazily resolved on attribute access (`__getattr__`) so non-P2P workloads pay zero import cost.
2. **First Call / Direct CUDA Graph Capture (`fso.dense.linear(...)` or `fso.moe.layer(...)`)**:
   - `ArchDispatcher` inspects `tensor.device` (`sm_90`, `sm_100`/`sm_103`, or `sm_120`) and resolves the per-device `DeviceContext` (SM count, L2 size, tuned JSON policy, and pre-allocated capture-safe scratch buffers).
   - `_core/loader.py` lazily `dlopen`s the bundled `libcute_dsl_runtime.so` (`RTLD_GLOBAL`) and loads the matching `libfso_kernels_<arch>.so` once via `tvm_ffi.load_module` (cached per arch; zero runtime compilation).
   - Inside a CUDA Graph capture, scratch allocations (`_core/buffers.py`, `_core/workspace.py`) never trigger host-device synchronization or dynamic re-allocations that corrupt replay pointers.
3. **Pareto Multi-Regime Dispatch (`_ops/<family>/<arch>.py` + `tuned/<arch>.json`)**:
   - Rather than forcing one monolithic kernel across incompatible hardware regimes (which leaves 2–4× performance on the table), each architecture ships a **minimal Pareto-optimal kernel frontier**:
     - **Decode (`M <= 64`, memory-bound)**: Swap-AB with in-cluster DSMEM Split-K (`sm_90a` / `sm_100f`) or warp-specialized small-M / single-launch `32×64` (`sm_120a`).
     - **Mid-`M` (1-wave occupancy)**: 1-SM / 2-SM single-wave tiles (`128×64`, `128×128`, `256×128`, `256×256_st`) with double-buffered `cp.async` bank-conflict-free residual prefetching (`sRes`) and fused Quant-Out (`linear_quantized`).
     - **Large-`M` Prefill (compute-bound)**: Persistent CLC / `TWO_SETS` TMA+WGMMA / Hybrid Stream-K tiles chasing peak Dual-Clock MFU.
   - **Zero Dead or Baseline Cubins (Gate 7)**: Every kernel in `build/manifest*.py` MUST be reachable from live `_ops/` dispatch code; dominated or legacy baseline cubins are statically rejected at build time by **Gate 7 (`gate_manifest_reachability`)**.
4. **Offline Build vs Runtime Separation**:
   - `nvidia-cutlass-dsl` (`cutlass.cute`) is strictly a **build-time** dependency used inside `CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py`.
   - Each kernel compiles in an isolated `spawn` subprocess (`max_tasks_per_child=1`, unique dump/cache dirs, SHA256 content-hash caching) to prevent CUTLASS global-cache pollution across kernels.

### Supported Architectures & Pareto-Optimal Kernel Inventory

| Target GPU | Build Arch | Shared Library | AOT Kernels | Covered Families | Key Architectural Highlights |
|---|---|---|---:|---|---|
| **H200** (`sm_90`) | `sm_90a` | `libfso_kernels_sm90a.so` | **117** | Quant (8), MoE Glue (11), Dense (78), MoE Grouped WGMMA (20) | Strictly isolated `kernels/sm90/` (zero NVRTC/JIT), `TWO_SETS` TMA+WGMMA, Swap-AB + DSMEM in-cluster Split-K, 5 MoE WGMMA families (`Cluster 2×1×1` Split-Gate/Up, 2-WG SwiGLU, 3D TMA masked), `FSO_BATCH_INVARIANT=1` |
| **B200 / B300** (`sm_100` / `sm_103`) | `sm_100f` / `sm_103a` | `libfso_kernels_sm100.so` | **77** | Quant (14), Dense (44), MoE (19) | `tcgen05` UMMA + TMEM 1-wave & CLC Dense Peak (`128x64`/`128x128`/`256x128_st`/`256x256_st`), double-buffered `cp.async` + 0-bank-conflict swizzled `sRes` residual epilogue, conflict-free 1-WG Fused Quant-Out, Swap-AB Split-K (`s2`/`s4`) & Persistent, 7-Warp Fused FC1+FC2 MoE with 224-thread `mSched` reset, 8-CTA DSMEM Cluster Routing, Zero-SMEM Combine, `128×{128,192,256}` MoE Prefill |
| **RTX 5090** (`sm_120`) | `sm_120a` | `libfso_kernels_sm120a.so` | **75** | Quant (10), Dense (20), MoE (28), Attention (12), P2P Comm (5) | Full-rate `QMMA.SF` MXFP8, single-launch `32×64` small-M + Persistent Hybrid Stream-K Dense, WS 3D-TMA MoE + 8-CTA Cluster Routing, `D=32..256` Unfolded-Softmax / Tail-Sanitized Attention (`D=256` Fat-CTA / Split-KV), PCIe Gen5 P2P `all_reduce` / `reduce_scatter` / `moe_combine_reduce` |
| **Total** | — | 3 `.so` Libraries | **269** | All 5 Op Families | 100% pure CuTe-DSL offline CPU AOT, `STACK=0, LOCAL=0` on all 269 cubins, **0 unreachable cubins** (7/7 gates PASS) |

---

## Verified Performance Highlights

All memory-bound metrics are measured under strict **Cold-L2 buffer rotation** (`>= 120 MiB` on H200's 60 MiB L2; `>= 192 MiB` on RTX 5090's 96 MiB L2; `> 384–411 MiB` on B300's 126 MiB L2) inside CUDA Graphs with live SM clock telemetry and post-timing replay verification.

### NVIDIA H200 SXM5 (`sm_90a`, 132 SMs, 4.80 TB/s HBM3e, 1,979 TFLOP/s FP8 @ 1980 MHz)
Measured Empirical Cold-Copy Floor: `4.145 TB/s` (`86.4%` of 4.80 TB/s). Full Stage H4 sign-off, 31/31 frozen contract runs, `74/74` arch-matrix match, and KDA audit in [docs/h4_sm90_report.md](docs/h4_sm90_report.md) & [docs/hack-audit-sm90.md](docs/hack-audit-sm90.md):

| Suite / Domain | Comparison vs `0.3.0` | Highlight Measurements |
|---|---|---|
| **MoE End-to-End (All 9 Official Suites, 139 cells)** | **129 / 139 wins (`92.8%`)**, **`-3.27%` geomean / `-2.18%` median** (9/9 suites win) | `fso_30a3 M=64`: **`3,978.5 GB/s` (96.0% Copy-Floor MBU, `148.25–149.34 µs`)**; `fso_30a3 M=8192`: **`662.4 TFLOPS` (`33.5%` MFU, `-11.4%`)**; `fso_35a3 M=8192`: **`542.3 TFLOPS` (`-11.6%`)** |
| **Dense (`dense_A` / `dense_B` / `dense_C` / `mlp_fwd` + Issue #12)** | `dense_A`: **63/95 wins (`-1.94%` med)**; `dense_B`: **24/34 (`-3.51%`)**; `dense_C`: **71/102 (`-3.45%`)** | `dense_A`: **`1,337 TFLOPS` (67.6% MFU)**, **`3.17 TB/s` (76.4% CF-MBU)**; `dense_C`: **`1,279 TFLOPS`**, **`3.12 TB/s`**; standalone `cubic_4096`: **`1,397 TFLOPS` (70.6% MFU)** |
| **Quant & MoE Glue (60 micro-shapes)** | **1.04× faster** vs `0.3.0` | Up to **92%+ Copy-Floor MBU** (`moe_topk` `1.224×–1.613×`, `silu_chunk_mul_quantize_1x128_sorted` `1.036×–1.212×`) |
| **Cold-Start & Serving CUDA-Graph Capture** | **Zero Runtime JIT** | 12-bucket Dense warmup + capture: **`0.75 s`** vs `0.3.0` **`26.61 s` (`35.5×` faster)**; 12-bucket MoE: **`0.90 s`** vs **`3.07 s` (`3.41×`)**; single-shape MoE first call up to **`2.74×`** faster |

### NVIDIA GeForce RTX 5090 (`sm_120a`, 170 SMs, 1,792 GB/s GDDR7, 838 TF MXFP8 @ 2407 MHz)
Measured Cold-Copy Floor: `1,515.1 GB/s`. Same-machine CUDA-Graph `0.3.0` vs `V2` comparisons across upstream Issues `#6` & `#12` and hardened `pytest -m perf` suites:

| Workload / Suite | Comparison vs `0.3.0` | Highlight Measurements |
|---|---|---|
| **Issue #6: 2× RTX 5090 PCIe Gen5 P2P (`fso.comm`, `M=1..64`)** | **2.45×–3.33× faster** than `0.3.0` NCCL (`fso.comm` is new in `V2`) | Fused `combine + all-reduce` delta: **`+1.79 µs`** (`M=1`, target `≤8`), **`+2.25 µs`** (`M=8`, target `≤8`), **`+4.04 µs`** (`M=32`, target `≤12`), **`+6.50 µs`** (`M=64`, target `≤16`); bit-exact across ranks, `0` atomics, `50.1 GB/s` BusBW (`90.2%` of 55.6 GB/s PCIe Gen5 ceiling) |
| **Issue #6: Qwen3.5-35B-A3B Family C EP=2 (`E_local=128`, `M=1..8192`)** | **10 / 10 EP=2 wins (`1.06×–1.11×`)** | `M=32`: **`144.91 µs` (`1,693 GB/s` = 94.5% GDDR7 spec, `1.11×`)**; `M=64`: **`1,677 GB/s` (`1.09×`)**; `M=8192`: **`326.7 TFLOPS` (`1.06×`)** |
| **Issue #12: TP2 LLM Projections & 48L Decode (`M=1, 32`)** | **All `M=32` rows win `1.05×–1.21×`**; **`M=1` `bf16 x` `1.08×`** | `qkv_tp2 M=32`: **`6.16 µs` (`1.21×`, `bf16 x`) / `5.12 µs` (`1.07×`, `2b`)**; `o_tp2 M=32`: **`6.18 µs` (`1.21×`)**; 48L `M=32`: **`592.6 µs` (`1.21×`, `-38.6%` vs cuBLAS)** / producer **`542.6 µs` (`1.15×`)** / all-2b **`463.2 µs` (`1.06×`)**; `decode_bf16x_16x2560x4096`: **`9.94 µs` (`1.10×`)** |
| **MXFP8 Attention (Prefill / Paged Prefill / Paged Decode)** | **1.02×–1.82×** (Prefill/Paged), **1.05×–2.80×** (Decode) | `decode B=1 KV=4096 D=256`: **`16.82 µs` (`2.80×`)**; `decode B=16 D=256`: **`1,589 GB/s` (`88.7%` spec)**; `paged_prefill D=128`: **`371.7 TFLOPS` (`1.82×`)**; `prefill D=256`: **`384.9 TFLOPS` (`1.38×`)** |
| **Quantization (`q128×128`)** | **`4.63×` faster** vs `0.3.0` | `q128x128 [16384×4096]`: **`177.5 µs` (`1,135 GB/s`)** vs `820.9 µs` (`245 GB/s`) |

### NVIDIA B300 SXM6 AC (`sm_103`, 148 SMs, 8.0 TB/s HBM3e, 4,927.3 TF FP8 @ 2032 MHz)
Measured Cold-Copy Floor: `6.33 TB/s` (`79.1%` of 8.0 TB/s). Same-machine CUDA-Graph `0.3.0` vs `V2` comparisons across upstream Issues `#12` & `#13` (34 MoE workloads + 195-layer Audio Tower + 48-layer LLM decode) and hardened `pytest -m perf`:

| Workload Family | Comparison vs `0.3.0` / `cuBLAS` | Highlight Measurements |
|---|---|---|
| **Issue #13: Family B Uniform (`E=128, M=1..8192`)** | **10 / 13 wins (`1.02×–1.09×`)** | `M=64`: **`97.78 µs` (`6,032 GB/s` = 95.3% Copy-Floor MBU, `1.04×`)**; `M=1280` (ptr-array): **`144.57 µs` (`668.4 TF`, `1.09×`)**; `M=2048`: **`176.49 µs` (`876.1 TF`, `1.07×`)** |
| **Issue #13: Skewed Zipf (`s=0.451` & `s=1.2`), Padded, EP=2 & Family C** | **Zipf 6/7 (`1.02×–1.10×`)**, **`B_ep2 M=1024` `1.25×`**, **Fam C `1.02×–1.07×`** | `B_ep2 (E_local=64) M=1024`: **`77.07 µs` (`502.8 TF`, `1.25×`)**; `zipf:1.2 M=1024`: **`136.96 µs` (`1.10×`)**; `zipf:0.451 M=2048`: **`907.8 TF` (`1.08×`)**; `padded 512\|1`: **`21.54 µs` (`+22.7%` pad vs `0.3.0`'s `+35.0%`, `1.02×`)** |
| **Issue #12: 48L LLM Decode & Projections (`qkv`, `o`)** | **48L `bf16 x` `1.01×–1.05×` (`M=1,16,48,64`)**, `qkv M=2048` **`1.03×`**, `o M=48/64/8192` **`1.01×–1.03×`** | `o M=48` (`bf16 x`): **`6.16 µs` (`1.06×`)**; `qkv M=64` (`bf16 x`): **`5.99 µs` (`1.05×`)**; `o M=2048` (`2b`, 1-wave `256×256`): **`15.85 µs` (`-28.8%` vs cuBLAS)**; `48L M=1`: **`506.3 µs` (`-28.3%` vs cuBLAS)** |
| **Issue #12: Full 195-Linear Audio Tower (Single CUDA Graph, `M=78..1079`)** | `M=1079` recommended **`1.02×`**, `fso_direct_bf16` **`1.01×–1.02×`** (`5/6` M's), `fso_old_chain` **`1.05×–1.06×`** | Double-buffered `cp.async` swizzled `sRes` saves `-71..-73 µs` at `M=1079`: recommended **`1,521.2 µs` (`229k`, `-21.7%` vs cuBLAS)**; `M=533` **`1,171.4 µs`** (`-15.7%`); `M=117` **`804.5 µs`** (`-25.6%`) |
| **Quantization (`q128×128`) & Zero Cold-Start JIT** | **`9.10×`** (`q128×128 [16384×4096]`), **Zero Runtime JIT** | `q128x128 [16384×4096]`: **`107.7 µs` (`1,869 GB/s`)** vs `979.9 µs` (`205 GB/s`); first `dense.linear`: **`617.5 ms`** (`dlopen`) vs `0.3.0` ~30–40 s cold JIT |

---

## Quick Start

### 1. Prerequisites

- **Runtime**: Python `>= 3.10`, CUDA `13.0+`, PyTorch `>= 2.11`, `apache-tvm-ffi >= 0.1.11`
- **Build-time only (AOT compilation)**: `nvidia-cutlass-dsl` (never imported at runtime) + CUDA toolkit (`cuobjdump` for Gate 6)

### 2. Offline CPU-Only AOT Build & 7-Gate Verification

No GPU is required during compilation:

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

### 3. Install / Use

```bash
# Editable install (after building _lib/ for your target arch)
pip install --no-build-isolation -e python

# Or run directly from source tree
PYTHONPATH=python python3 -c "import fish_scales_ops as fso; print(fso.build_info())"
```

### 4. Pytest Test Suite

Configured via [pytest.ini](pytest.ini) with markers `cpu`, `sm90`, `sm100`, `sm120`, `multi_gpu`, `perf`, and `ref_030`:

```bash
# CPU-only unit, contract, and routing tests (no GPU required)
pytest tests/cpu/

# Full correctness & architecture parity suite on target GPU (excludes perf benchmarks)
pytest tests/ -m "not perf"

# Performance / roofline benchmarks
pytest -m perf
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

### MXFP8 Flash Attention (`fso.attention`, `sm_120a`)

```python
import torch
import fish_scales_ops as fso

B, S, Hq, Hkv, D = 4, 2048, 32, 8, 128
q = torch.randn(B, S, Hq, D, dtype=torch.bfloat16, device="cuda")
k = torch.randn(B, S, Hkv, D, dtype=torch.bfloat16, device="cuda")
v = torch.randn(B, S, Hkv, D, dtype=torch.bfloat16, device="cuda")

out = fso.attention.mxfp8_fwd(q, k, v, causal=True)
```

### 2-GPU PCIe Gen5 P2P Collectives (`fso.comm`, `sm_120a`)

```python
import fish_scales_ops as fso

comm = fso.comm.prepare(world_size=2, rank=rank, max_tokens=4096, hidden=2048)
y = fso.comm.all_reduce(x, comm, residual=res, norm_weight=gamma)
```

---

## Testing, 7-Gate CI & Adversarial Audits

- **7 Automated Build Gates (`CUDA_VISIBLE_DEVICES="" python3 build/gates.py`)**:
  1. **Gate 1 — Contract Snapshot**: Exact parity on 59 `torch.ops` schemas, 85 signatures, `__all__` exports, and 5 `FakeTensor` registrations (`contracts/0.3.0/`).
  2. **Gate 2 — Frozen `0.3.0` Public Surface**: Runs unmodified `contracts/0.3.0/tests/test_public_surface.py`.
  3. **Gate 3 — Clean Import**: Verifies `python3 -W error::DeprecationWarning -c 'import fish_scales_ops'` loads zero `cutlass`, zero `tvm_ffi`, and triggers zero CUDA initialization.
  4. **Gate 4 — Tuning Policy Alignment**: Validates `tuned/{sm90a,sm100,sm120a}.json` against `spec/tuning_schema.py`.
  5. **Gate 5 — Host Routing AST Lint**: Static AST audit guaranteeing clean `_ops/` routing hygiene and zero forbidden runtime JIT calls.
  6. **Gate 6 — Embedded ELF Binary & SASS Audit**: Runs `cuobjdump -res-usage` directly on every `.o` embedded CUDA ELF (`STACK=0, LOCAL=0, REG<=cap` across all **269** cubins), verifies pairwise cubin SHA256 uniqueness, and audits `sm_90a` SASS stage-release (`UNWAITED=0`).
  7. **Gate 7 — Manifest Reachability (Zero Dead Cubins)**: Statically verifies that **100%** of manifest kernels (`117 sm_90a`, `77 sm_100f`, `75 sm_120a` — **0 unreachable**) are referenced by live `_ops/` dispatch code.
- **Hardened Modular Pytest & Contract Tests**: Organized `pytest` suites under `tests/` (`tests/utils/{check,bench}.py`, `tests/cpu/`, `tests/{quant,dense,moe,attention,comm}/`) enforcing per-row `max_row_rel_l2`, dequantized-FP64 exact-GEMM checks, multi-slot post-timing OOD CUDA Graph mutation replay (`rl2 <= 1e-3 & cos >= 0.99999`), and `0.3.0` parity, plus frozen compatibility contracts under `contracts/0.3.0/tests/`.
- **Independent Adversarial Audits & 10/10 Remediation**: Full KDA-style checklists (Checklist A–H + 6 Verifier Defenses), FP64/OOD/1,000-call TMA leak probes, and verified silicon fixes for all 7 confirmed findings (SM120 `0x7F` KV-tail V sanitization, `softmax_scale==0.0`, `R2-C1` unfolded softmax; SM100 `Sm100MoEFusedFc1Fc2Gemm` 224-thread `mSched` reset, `linear_fp8` 16B residual alignment, `repack_mxfp8_scales` 128×4 atom layout, and `K==0` dense handling) are documented in [docs/hack-audit.md](docs/hack-audit.md), [docs/hack-audit-sm100.md](docs/hack-audit-sm100.md), and [docs/hack-audit-sm90.md](docs/hack-audit-sm90.md).
- **Legal Input & Concurrency Specification**:
  - `K == 0` is handled consistently across dense entrypoints (evaluating epilogues on zero matmul output).
  - `quantize_1x32*` uses IEEE `maxNum` for block amax: finite + `NaN` blocks preserve the `NaN` element (`0x7F`) in the quantized FP8 output, while `±Inf` saturates to max finite FP8 (`±448 × 2^127`).
  - Per-device scratch pools (`_core/buffers.py`, `_core/workspace.py`) are designed for single-stream sequential and CUDA Graph execution (do not launch concurrent conflicting ops on separate streams on the same device without external synchronization).
  - On `sm_120a`, Hybrid Stream-K `linear` and pure Data-Parallel `linear_quantized` may differ slightly by FP32 split reduction order (`rel_l2 <= 1.5e-4`); set `FSO_DISABLE_STREAMK=1` for bit-exact DP reduction parity.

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
├── bench/                                   # Honest Cold-L2 MBU & Dual-Clock MFU standalone benchmark scripts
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
