# fish-scales-ops (V2)

[English](README.md) | [简体中文](README_zh.md)

**Pure CuTe-DSL + Offline CPU-Only AOT + TVM-FFI + Pure-Python `torch.library`** GPU kernel library (branch `V2`) covering NVIDIA Hopper (**H200 `sm_90a`**) and NVIDIA Blackwell (**B200 / B300 `sm_100f` / `sm_103a`** and **RTX 5090 `sm_120a`**).

**fish-scales-ops V2** delivers **100% `0.3.0` public API & contract parity** (59 `torch.ops` schemas, 85 function signatures, `torch.compile(fullgraph=True)`, and first-call CUDA Graph capture safety) while eliminating C++ CUDA extensions, eliminating runtime NVRTC/JIT compilation, and keeping `import fish_scales_ops` completely free of `cutlass` and `tvm_ffi` imports.

---

## Key Features

- **Zero Runtime JIT & Zero C++ Extensions**: All **292** GPU kernels are authored in pure Python **CuTe-DSL** and compiled offline on CPU (`CUDA_VISIBLE_DEVICES=""`) via isolated `spawn` workers into architecture-specific shared libraries (`libfso_kernels_sm90a.so`, `libfso_kernels_sm100.so`, `libfso_kernels_sm120a.so`) using **TVM-FFI**.
- **Clean, Instant Import & First-Call CUDA Graph Capture**: `import fish_scales_ops` imports neither `cutlass` nor `tvm_ffi` and emits zero `DeprecationWarning`s. Kernels are lazily loaded per device via `dlopen` + `tvm_ffi.load_module` (`ArchDispatcher`) on first call and are safe for direct first-call CUDA Graph capture without eager warmup.
- **Modular `_ops` & Parameterized Hybrid Routing**: Architecture-specific dispatch lives cleanly under `_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py`, with routing thresholds, tile selection, PDL flags, and batch-invariance policies externalized into schema-validated JSON tables (`tuned/{sm90a,sm100,sm120a}.json`) rather than opaque C++ heuristics.
- **6-Gate Automated CI & Independent KDA Adversarial Audits**: Every compiled kernel is audited directly from its embedded `.o` CUDA ELF (`STACK=0, LOCAL=0, REG<=cap`, pairwise cubin SHA256 uniqueness, and `sm_90a` SASS stage-release checks) and verified against pure FP64 references, OOD/extreme inputs, and post-timing in-place mutated CUDA Graph replays (modeled after [NVlabs/kda](https://github.com/NVlabs/kda)).

---

## Architecture

![fish-scales-ops Architecture](docs/architecture.png)

```mermaid
flowchart TB
    subgraph L1["1. Public Python API & 0.3.0 Contract (python/fish_scales_ops/)"]
        API["fso.dense | fso.moe | fso.attention | fso.compat | fso.comm (lazy)"]
    end

    subgraph L2["2. Modular torch.library Ops & Parameterized Hybrid Routing"]
        REG["_ops/register.py (59 op schemas, 85 sigs, FakeTensor / fullgraph compile)"]
        OPS["_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py"]
        CORE["_core/{buffers,config,device_ctx,fast_divmod,loader,routing,workspace}.py"]
        TUNED["tuned/{sm90a,sm100,sm120a}.json (Offline-Tuned Policy Tables)"]
    end

    subgraph L3["3. Lazy Multi-Arch TVM-FFI Loader (Zero Runtime JIT)"]
        LOADER["_core/loader.py (dlopen libcute_dsl_runtime.so RTLD_GLOBAL + tvm_ffi.load_module)"]
        SO90["_lib/libfso_kernels_sm90a.so (117 AOT Kernels)"]
        SO100["_lib/libfso_kernels_sm100.so (97 AOT Kernels)"]
        SO120["_lib/libfso_kernels_sm120a.so (78 AOT Kernels)"]
    end

    subgraph L4["4. Pure CuTe-DSL Kernels & Offline CPU-Only AOT Build (292 Total)"]
        COMMON["kernels/common/ (quant_math, epilogue, mma_sm120, sync)"]
        K90["kernels/sm90/ — H200 sm_90a (117 Kernels, strictly isolated)"]
        K100["kernels/sm100/ — B200/B300 sm_100f/sm_103a (97 Kernels)"]
        K120["kernels/sm120/ — RTX 5090 sm_120a (78 Kernels)"]
        BUILD["build/aot_build.py + build/gates.py (6 Automated Gates)"]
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

### Supported Architectures & Kernel Inventory

| Target GPU | Build Arch | Shared Library | AOT Kernels | Covered Families | Key Architectural Highlights |
|---|---|---|---:|---|---|
| **H200** (`sm_90`) | `sm_90a` | `libfso_kernels_sm90a.so` | **117** | Quant (8), MoE Glue (11), Dense (78), MoE Grouped WGMMA (20) | Strictly isolated `kernels/sm90/` (zero NVRTC/JIT), `TWO_SETS` TMA+WGMMA, Swap-AB + DSMEM in-cluster Split-K, 5 MoE WGMMA families (`Cluster 2×1×1` Split-Gate/Up, 2-WG SwiGLU, 3D TMA masked), `FSO_BATCH_INVARIANT=1` |
| **B200 / B300** (`sm_100` / `sm_103`) | `sm_100f` / `sm_103a` | `libfso_kernels_sm100.so` | **97** | Quant (14), Dense (64), MoE (19) | `tcgen05` UMMA + TMEM 1-wave & CLC Dense Peak (`128x128`/`256x128_st`), conflict-free 1-WG Fused Quant-Out (`128x64`/`128x128`/`256x128`), coalesced `sRes` epilogue, Swap-AB Tier-0b Split-K & Persistent, 7-Warp Fused FC1+FC2 MoE with 224-thread `mSched` reset, 8-CTA DSMEM Cluster Routing, Zero-SMEM Combine, `128×{128,192,256}` MoE Prefill |
| **RTX 5090** (`sm_120`) | `sm_120a` | `libfso_kernels_sm120a.so` | **78** | Quant (10), Dense (20), MoE (31), Attention (12), P2P Comm (5) | Full-rate `QMMA.SF` MXFP8, Persistent Hybrid Stream-K Dense, WS 3D-TMA MoE + 8-CTA Cluster Routing, `D=32..256` Unfolded-Softmax / Tail-Sanitized Attention (`D=256` Fat-CTA / Split-KV), PCIe Gen5 P2P `all_reduce` / `reduce_scatter` / `moe_combine_reduce` |
| **Total** | — | 3 `.so` Libraries | **292** | All 5 Op Families | 100% pure CuTe-DSL offline CPU AOT, `STACK=0, LOCAL=0` on all 292 cubins (6/6 gates PASS) |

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
| **Issue #12: TP2 LLM Projections & 48L Decode (`M=1, 32`)** | **`o_tp2 M=32` `1.21×`**, **`qkv_tp2 M=1` `1.12×`**, **48L `bf16 x` `1.08×` / `1.04×`** | `o_tp2 M=32` (`bf16 x`): **`6.18 µs` vs `7.50 µs` (`1.21×`)**; 48L TP2 `bf16 x`: **`308.1 µs` (`M=1`, -59.9% vs cuBLAS)** / **`691.4 µs` (`M=32`, -28.3%)** |
| **MXFP8 Attention (Prefill / Paged Prefill / Paged Decode)** | **1.02×–1.82×** (Prefill/Paged), **1.05×–2.80×** (Decode) | `decode B=1 KV=4096 D=256`: **`16.82 µs` (`2.80×`)**; `decode B=16 D=256`: **`1,589 GB/s` (`88.7%` spec)**; `paged_prefill D=128`: **`371.7 TFLOPS` (`1.82×`)**; `prefill D=256`: **`384.9 TFLOPS` (`1.38×`)** |
| **Quantization (`q128×128`)** | **`4.63×` faster** vs `0.3.0` | `q128x128 [16384×4096]`: **`177.5 µs` (`1,135 GB/s`)** vs `820.9 µs` (`245 GB/s`) |

### NVIDIA B300 SXM6 AC (`sm_103`, 148 SMs, 8.0 TB/s HBM3e, 4,927.3 TF FP8 @ 2032 MHz)
Measured Cold-Copy Floor: `6.33 TB/s` (`79.1%` of 8.0 TB/s). Same-machine CUDA-Graph `0.3.0` vs `V2` comparisons across upstream Issues `#12` & `#13` (34 MoE workloads + 195-layer Audio Tower + 48-layer LLM decode) and hardened `pytest -m perf`:

| Workload Family | Comparison vs `0.3.0` / `cuBLAS` | Highlight Measurements |
|---|---|---|
| **Issue #13: Family B Uniform (`E=128, M=1..8192`)** | **10 / 13 wins (`1.02×–1.09×`)** | `M=64`: **`97.78 µs` (`6,032 GB/s` = 95.3% Copy-Floor MBU, `1.04×`)**; `M=1280` (ptr-array): **`144.57 µs` (`668.4 TF`, `1.09×`)**; `M=2048`: **`176.49 µs` (`876.1 TF`, `1.07×`)** |
| **Issue #13: Skewed Zipf (`s=0.451` & `s=1.2`), Padded, EP=2 & Family C** | **Zipf 6/7 (`1.02×–1.10×`)**, **`B_ep2 M=1024` `1.25×`**, **Fam C `1.02×–1.07×`** | `B_ep2 (E_local=64) M=1024`: **`77.07 µs` (`502.8 TF`, `1.25×`)**; `zipf:1.2 M=1024`: **`136.96 µs` (`1.10×`)**; `zipf:0.451 M=2048`: **`907.8 TF` (`1.08×`)**; `padded 512\|1`: **`21.54 µs` (`+22.7%` pad vs `0.3.0`'s `+35.0%`, `1.02×`)** |
| **Issue #12: 48L LLM Decode & Projections (`qkv`, `o`)** | **48L `bf16 x` `1.01×–1.05×` (`M=1,16,48,64`)**, `qkv M=2048/8192` **`1.04×/1.02×`** | `o M=48` (`bf16 x`): **`6.15 µs` (`1.06×`)**; `qkv M=64` (`bf16 x`): **`5.99 µs` (`1.05×`)**; `o M=48/64` (`2b`): **`1.03×`**; `48L M=1`: **`506.1 µs` (-28.4% vs cuBLAS)** |
| **Issue #12: Full 195-Linear Audio Tower (Single CUDA Graph, `M=78..1079`)** | `fso_old_chain` **`1.06×`**, `fso_direct_bf16` **`1.01×–1.02×`**, `recommended` **`-12.9%..-25.7%` vs cuBLAS** | `M=117` recommended combo: **`803.9 µs` (`229k`, `-25.7%` vs cuBLAS)**; `M=1079` recommended combo: **`1,592.4 µs` (`229k`, `-18.0%` vs cuBLAS)** |
| **Quantization (`q128×128`) & Zero Cold-Start JIT** | **`9.10×`** (`q128×128 [16384×4096]`), **Zero Runtime JIT** | `q128x128 [16384×4096]`: **`107.7 µs` (`1,869 GB/s`)** vs `979.9 µs` (`205 GB/s`); first `dense.linear`: **`617.5 ms`** (`dlopen`) vs `0.3.0` ~30–40 s cold JIT |

---

## Quick Start

### 1. Prerequisites

- **Runtime**: Python `>= 3.10`, CUDA `13.0+`, PyTorch `>= 2.11`, `apache-tvm-ffi >= 0.1.11`
- **Build-time only (AOT compilation)**: `nvidia-cutlass-dsl` (never imported at runtime) + CUDA toolkit (`cuobjdump` for Gate 6)

### 2. Offline CPU-Only AOT Build

No GPU is required during compilation:

```bash
# Build for H200 (sm_90a — 117 kernels)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_90a --jobs 16

# Build for B200 / B300 (sm_100f — 97 kernels)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_100f --jobs 16

# Build for RTX 5090 (sm_120a — 78 kernels)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_120a --jobs 8

# Verify all 6 static, contract, import, AST, and ELF binary gates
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

## Testing, Benchmarking & Audits

- **6 Automated Build Gates**: `CUDA_VISIBLE_DEVICES="" python3 build/gates.py` checks (1) `0.3.0` op schema & signature snapshot, (2) frozen `test_public_surface.py`, (3) clean import (`-W error::DeprecationWarning`, zero `cutlass`/`tvm_ffi`), (4) tuning table alignment, (5) host-routing AST lint, and (6) embedded `.o` ELF `cuobjdump -res-usage` (`STACK=0, LOCAL=0, REG<=cap` across all **292** cubins), pairwise cubin SHA256 uniqueness, and `sm_90a` SASS stage-release checks.
- **Hardened Modular Pytest & Contract Tests**: Organized `pytest` suites under `tests/` (`tests/utils/{check,bench}.py`, `tests/cpu/`, `tests/{quant,dense,moe,attention,comm}/`) enforcing per-row `max_row_rel_l2`, dequantized-FP64 exact-GEMM checks, multi-slot post-timing OOD CUDA Graph mutation replay (`rl2 <= 1e-3 & cos >= 0.99999`), and `0.3.0` parity, plus frozen compatibility contracts under `contracts/0.3.0/tests/`.
- **Independent Adversarial Audits & 10/10 Remediation**: Full KDA-style checklists (Checklist A–H + 6 Verifier Defenses), FP64/OOD/1,000-call TMA leak probes, and verified silicon fixes for all 7 confirmed findings (SM120 `0x7F` KV-tail V sanitization, `softmax_scale==0.0`, `R2-C1` unfolded softmax; SM100 `Sm100MoEFusedFc1Fc2Gemm` 224-thread `mSched` reset, `linear_fp8` 16B residual alignment, `repack_mxfp8_scales` 128×4 atom layout, and `K==0` dense handling) are documented in [docs/hack-audit.md](docs/hack-audit.md), [docs/hack-audit-sm100.md](docs/hack-audit-sm100.md), and [docs/hack-audit-sm90.md](docs/hack-audit-sm90.md).
- **Legal Input & Concurrency Specification**:
  - `K == 0` is handled consistently across dense entrypoints (evaluating epilogues on zero matmul output).
  - `quantize_1x32*` uses IEEE `maxNum` for block amax: finite + `NaN` blocks preserve the `NaN` element (`0x7F`) in the quantized FP8 output, while `±Inf` saturates to max finite FP8 (`±448 × 2^127`).
  - Per-device scratch pools (`_core/buffers.py`, `_core/workspace.py`) are designed for single-stream sequential and CUDA Graph execution (do not launch concurrent conflicting ops on separate streams on the same device without external synchronization).
  - On `sm_120a`, Hybrid Stream-K `linear` and pure Data-Parallel `linear_quantized` may differ slightly by FP32 split reduction order (`rel_l2 <= 1.5e-4`); set `FSO_DISABLE_STREAMK=1` for bit-exact DP reduction parity.

---

## Repository Layout

```text
.
├── build/                 # Offline CPU-only AOT compiler (aot_build.py), manifests (sm_90a/sm_100f/sm_120a), 6-gate checker (gates.py)
├── kernels/
│   ├── common/            # Shared CuTe-DSL math, epilogue, sync, and MMA primitives
│   ├── sm90/              # 117 pure CuTe-DSL kernels for H200 (sm_90a, strictly isolated)
│   ├── sm100/             # 97 pure CuTe-DSL kernels for B200/B300 (sm_100f / sm_103a)
│   └── sm120/             # 78 pure CuTe-DSL kernels for RTX 5090 (sm_120a)
├── python/fish_scales_ops/
│   ├── _core/             # Unified buffers, ArchDispatcher, lazy TVM-FFI loader, hybrid router, fast_divmod, workspace, config
│   ├── _ops/              # Pure-Python torch.library registration & modular {quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py
│   ├── dense/ moe/ attention/ comm/ compat/ gemm/  # Public Python API surfaces
│   └── include/fso/       # C activation contract header (activation_contract.h)
├── tuned/                 # Offline-tuned routing policy JSONs (sm90a.json, sm100.json, sm120a.json)
├── spec/                  # Op schema, quantization contract, and tuning schema definitions
├── contracts/0.3.0/       # Frozen 0.3.0 contract snapshots & regression test suite
├── tests/                 # Pytest suite (conftest.py, utils/, cpu/, quant/, dense/, moe/, attention/, comm/)
├── bench/                 # Honest Cold-L2 MBU & Dual-Clock MFU benchmark harness
├── runs/audit/            # Independent KDA FP64/OOD/CUDA-Graph adversarial probe scripts
└── docs/                  # Architecture diagram (architecture.png), H200 H0–H4 reports, and KDA audit reports
```

---

## License

Licensed under the **Apache License 2.0** (see `python/pyproject.toml`). Vendored SM100 base templates under `kernels/sm100/_vendor/flashinfer_sm100_blockscaled/` retain their upstream Apache-2.0 `LICENSE` and `TRIM.diff`.
