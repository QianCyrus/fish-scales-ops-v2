# fish-scales-ops v2 (`fso_v2`)

[English](README.md) | [简体中文](README_zh.md)

**Pure CuTe-DSL + Offline CPU-Only AOT + TVM-FFI + Pure-Python `torch.library`** GPU kernel library for NVIDIA Blackwell architectures (**RTX 5090 `sm_120a`** and **B200 / B300 `sm_100f` / `sm_103`**).

`fso_v2` delivers **100% `0.3.0` public API & contract parity** (59 `torch.ops` schemas, 85 function signatures, `torch.compile(fullgraph=True)`, and first-call CUDA Graph capture safety) while eliminating C++ CUDA extensions, eliminating runtime JIT compilation, and keeping `import fish_scales_ops` completely free of `cutlass` and `tvm_ffi` imports.

---

## Key Features

- **Zero Runtime JIT & Zero C++ Extensions**: All kernels are authored in pure Python **CuTe-DSL** and compiled offline on CPU (`CUDA_VISIBLE_DEVICES=""`) via isolated `spawn` workers into architecture-specific shared libraries (`libfso_kernels_sm120a.so`, `libfso_kernels_sm100.so`) using **TVM-FFI**.
- **Clean, Instant Import & First-Call CUDA Graph Capture**: `import fish_scales_ops` imports neither `cutlass` nor `tvm_ffi` and emits zero `DeprecationWarning`s. Kernels are lazily loaded via `dlopen` + `tvm_ffi.load_module` on first call and are safe for direct first-call CUDA Graph capture without eager warmup.
- **Parameterized Hybrid Routing**: Routing thresholds, tile selection, PDL flags, and batch-invariance policies are externalized into schema-validated JSON tables (`tuned/sm120a.json`, `tuned/sm100.json`) rather than opaque C++ heuristics.
- **6-Gate Automated CI & Independent KDA Adversarial Audits**: Every compiled kernel is audited directly from its embedded `.o` CUDA ELF (`STACK=0, LOCAL=0, REG<=cap`, pairwise cubin SHA256 uniqueness) and verified against pure FP64 references, OOD/extreme inputs, and post-timing in-place mutated CUDA Graph replays (modeled after [NVlabs/kda](https://github.com/NVlabs/kda)).

---

## Architecture

![fso_v2 Architecture](docs/fso_v2_architecture.png)

```mermaid
flowchart TB
    subgraph L1["1. Public Python API & 0.3.0 Contract (python/fish_scales_ops/)"]
        API["fso.dense | fso.moe | fso.attention | fso.compat | fso.comm (lazy)"]
    end

    subgraph L2["2. Pure-Python torch.library & Parameterized Hybrid Routing"]
        REG["_ops/register.py (59 op schemas, 85 sigs, FakeTensor / fullgraph compile)"]
        OPS["_ops/{_quant,_dense,_moe,_attn,_comm}_ops.py + _core/{config,device_ctx,routing,workspace}.py"]
        TUNED["tuned/{sm120a,sm100}.json (Offline-Tuned Policy Tables)"]
    end

    subgraph L3["3. Lazy Multi-Arch TVM-FFI Loader (Zero Runtime JIT)"]
        LOADER["_core/loader.py (dlopen libcute_dsl_runtime.so RTLD_GLOBAL + tvm_ffi.load_module)"]
        SO120["_lib/libfso_kernels_sm120a.so (78 AOT Kernels)"]
        SO100["_lib/libfso_kernels_sm100.so (92 AOT Kernels)"]
    end

    subgraph L4["4. Pure CuTe-DSL Kernels & Offline CPU-Only AOT Build"]
        COMMON["kernels/common/ (quant_math, epilogue, mma_sm120, sync)"]
        K120["kernels/sm120/ — RTX 5090 sm_120a (78 Kernels)"]
        K100["kernels/sm100/ — B200/B300 sm_100f (92 Kernels)"]
        BUILD["build/aot_build.py + build/gates.py (6 Automated Gates)"]
    end

    API --> REG --> OPS --> LOADER
    TUNED --> OPS
    LOADER --> SO120
    LOADER --> SO100
    COMMON --> K120 --> BUILD --> SO120
    COMMON --> K100 --> BUILD --> SO100
```

### Supported Architectures & Kernel Inventory

| Target GPU | Build Arch | Shared Library | AOT Kernels | Covered Families | Key Architectural Highlights |
|---|---|---|---:|---|---|
| **RTX 5090** (`sm_120`) | `sm_120a` | `libfso_kernels_sm120a.so` | **78** | Quant (10), Dense (20), MoE (31), Attention (12), P2P Comm (5) | Full-rate `QMMA.SF` MXFP8, Persistent Hybrid Stream-K Dense, WS 3D-TMA MoE + 8-CTA Cluster Routing, `D=256` Fat-CTA / Split-KV Attention, PCIe Gen5 P2P `all_reduce` / `reduce_scatter` / `moe_combine_reduce` |
| **B200 / B300** (`sm_100` / `sm_103`) | `sm_100f` / `sm_103a` | `libfso_kernels_sm100.so` | **92** | Quant (14), Dense (59), MoE (19) | `tcgen05` UMMA + TMEM Dense Peak / Fused Quant-Out / Swap-AB Split-K & Persistent, 7-Warp Dedicated-Scheduler Fused FC1+FC2 MoE + `sEpi` `STG.128`, 8-CTA DSMEM Cluster Routing, Zero-SMEM Combine, `128×{128,192,256}` MoE Prefill |

---

## Verified Performance Highlights

All memory-bound metrics are measured under strict **Cold-L2 buffer rotation** (`>= 192 MiB` on RTX 5090's 96 MiB L2; `> 384–411 MiB` on B300's 126 MiB L2) inside CUDA Graphs with live SM clock telemetry and post-timing replay verification.

### NVIDIA GeForce RTX 5090 (`sm_120a`, 170 SMs, 1,792 GB/s GDDR7, 838 TF MXFP8 @ 2407 MHz)
Measured Cold-Copy Floor: `1,515.1 GB/s`. **130 / 130 wins vs `0.3.0`** (`min 1.03×`, see [docs/hack-audit.md](docs/hack-audit.md) & [bench/README.md](bench/README.md)):

| Suite | Geomean vs `0.3.0` | Win Rate | Peak Achieved Throughput / Efficiency |
|---|---:|---:|---|
| **MoE EP=2 (Uniform / Zipf / Padded)** | **1.073× / 1.066× / 1.098×** | 34 / 34 | `M=128`: **`1,708 GB/s` (95.3% MBU)**; `M=8192`: **`353.3 TFLOPS`** |
| **Dense TP=2 (Decode + Prefill)** | **1.190×** | 78 / 78 | `M=1`: **`1,697 GB/s` (94.7% MBU)**; `4096³` warm: **`750.3 TFLOPS` (89.5% spec)** |
| **MXFP8 Attention Prefill (`D=256`)** | **1.783×** | 5 / 5 | `S=8192`: **`571.2 TFLOPS`** |
| **MXFP8 Paged Prefill (`D=256`)** | **2.384×** | 3 / 3 | `B=4, Q=512`: **`493.8 TFLOPS`** (`147.9 µs`) |
| **MXFP8 Paged Decode** | **3.887×** | 10 / 10 | `B=1, KV=8192`: **21.52×**; `B=64, KV=8192`: **`1,584 GB/s` (88.4% MBU)** |

### NVIDIA B300 SXM6 AC (`sm_103`, 148 SMs, 8.0 TB/s HBM3e, 4,927.3 TF FP8 @ 2032 MHz)
Measured Cold-Copy Floor: `6.33 TB/s` (`79.1%` of 8.0 TB/s). Full audit & logs in [docs/hack-audit-sm100.md](docs/hack-audit-sm100.md):

| Workload Family | Comparison vs `0.3.0` / `cuBLAS` | Highlight Measurements |
|---|---|---|
| **MoE End-to-End (`fso.moe.layer`, 4-leg ABBA)** | **28 / 28 wins vs `0.3.0` (`1.007×–1.074×`)** | `C_tp1 M=64`: **`6.495 TB/s` (81.2% of 8 TB/s)**; `C_tp1 M=2048`: **1.074×**; `C_tp1 M=4096`: **1.072×** (`784.4 TF`); `B_tp1 M=4096`: **`1,137.3 TFLOPS`** |
| **Dense Decode Cold-L2 (`>406 MiB` weight ring)** | **22/24 ≥ `0.3.0` (`1.00×–1.21×`)**, **24/24 vs `cuBLAS` (`1.18×–2.42×`)** | `llm_gate_up M=16`: **`6.20 µs` (`4.425 TB/s` = 70.0% copy floor)**; `audio_conv_out M=16`: **`4.61 µs` (1.21× vs `0.3.0`, 1.90× vs `cuBLAS`)** |
| **Dense Compute & Fused Epilogue** | Parity to **1.071×** vs `0.3.0`; **2.30×–2.40×** vs `cuBLAS` fused | `audio_fc1` bias+erf-GELU: **`34.17 µs` (2.40× vs `cuBLAS+pt`)**; `audio_fc1` fused quant-out: **`39.90 µs` (1.071× vs `0.3.0`, 2.30× vs `cuBLAS+qout`)**; `cubic_8192`: **`3,218.6 TFLOPS` (65.3% MFU)** |
| **Quantization (`128×128` / Grouped Gather)** | **5.59×** (`q128×128`), **1.48×–1.91×** (grouped gather) | `q128×128 [4096×4096]`: `43.04 µs` vs `240.71 µs` |
| **Cold-Start Latency** | **Zero Runtime JIT** | First `dense.linear (M=1)`: **`617.5 ms`** (one-time `dlopen`) vs `0.3.0` `1,702 ms` warm cache (~30–40 s cold `cute.compile`) |

---

## Quick Start

### 1. Prerequisites

- **Runtime**: Python `>= 3.10`, CUDA `13.0+`, PyTorch `>= 2.11`, `apache-tvm-ffi >= 0.1.11`
- **Build-time only (AOT compilation)**: `nvidia-cutlass-dsl` (never imported at runtime) + CUDA toolkit (`cuobjdump` for Gate 6)

### 2. Offline CPU-Only AOT Build

No GPU is required during compilation:

```bash
# Build for RTX 5090 (sm_120a — 78 kernels)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_120a --jobs 8

# Build for B200 / B300 (sm_100f — 92 kernels)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_100f --jobs 16

# Verify all 6 static, contract, import, AST, and ELF binary gates
CUDA_VISIBLE_DEVICES="" python3 build/gates.py --arch sm_120a   # or --arch sm_100f
```

### 3. Install / Use

```bash
# Editable install (after building _lib/ for your target arch)
pip install --no-build-isolation -e python

# Or run directly from source tree
PYTHONPATH=python python3 -c "import fish_scales_ops as fso; print(fso.build_info())"
```

---

## Usage Examples

### Dense MXFP8 Linear (`fso.dense`)

```python
import torch
import fish_scales_ops as fso

x = torch.randn(64, 2560, dtype=torch.bfloat16, device="cuda")
w = torch.randn(4096, 2560, dtype=torch.bfloat16, device="cuda")
bias = torch.randn(4096, dtype=torch.bfloat16, device="cuda")

dw = fso.dense.prepare_weight(w, format="mxfp8")
y = fso.dense.linear(x, dw, bias=bias, activation="gelu_erf")

# Fused GEMM + activation + MXFP8 output quantization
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

experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")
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

- **6 Automated Build Gates**: `CUDA_VISIBLE_DEVICES="" python3 build/gates.py` checks (1) `0.3.0` op schema & signature snapshot, (2) frozen `test_public_surface.py`, (3) clean import (`-W error::DeprecationWarning`, zero `cutlass`/`tvm_ffi`), (4) tuning table alignment, (5) host-routing AST lint, and (6) embedded `.o` ELF `cuobjdump -res-usage` (`STACK=0, LOCAL=0, REG<=cap`) + pairwise cubin SHA256 uniqueness.
- **Contract & Parity Tests**: Frozen `0.3.0` suite under `contracts/0.3.0/tests/` and architecture parity / concurrency tests under `tests/`.
- **Benchmarks**: See [bench/README.md](bench/README.md) for RTX 5090 (`sm_120a`) Cold-DRAM MBU & Dual-Clock MFU benchmarking, and `runs/audit/probe_honest_mfu_mbu.py` for B300 (`sm_100f`).
- **Independent Adversarial Audits**: Full KDA-style checklists, FP64/OOD probes, and remediation logs are documented in [docs/hack-audit.md](docs/hack-audit.md) (`sm_120a`) and [docs/hack-audit-sm100.md](docs/hack-audit-sm100.md) (`sm_100f`).

---

## Repository Layout

```text
.
├── build/                 # Offline CPU-only AOT compiler (aot_build.py), manifests, 6-gate checker (gates.py)
├── kernels/
│   ├── common/            # Shared CuTe-DSL math, epilogue, sync, and MMA primitives
│   ├── sm120/             # 78 pure CuTe-DSL kernels for RTX 5090 (sm_120a)
│   └── sm100/             # 92 pure CuTe-DSL kernels for B200/B300 (sm_100f / sm_103)
├── python/fish_scales_ops/
│   ├── _core/             # Lazy multi-arch TVM-FFI loader, hybrid router, device_ctx, workspace, config
│   ├── _ops/              # Pure-Python torch.library op registration & per-family dispatch
│   ├── dense/ moe/ attention/ comm/ compat/ gemm/  # Public Python API surfaces
│   └── include/fso/       # C activation contract header (activation_contract.h)
├── tuned/                 # Offline-tuned routing policy JSONs (sm120a.json, sm100.json)
├── spec/                  # Op schema, quantization contract, and tuning schema definitions
├── contracts/0.3.0/       # Frozen 0.3.0 contract snapshots & regression test suite
├── tests/                 # Parity, 2-GPU P2P, and Issue #11 concurrency stress tests
├── bench/                 # Honest Cold-L2 MBU & Dual-Clock MFU benchmark harness
├── runs/audit/            # Independent KDA FP64/OOD/CUDA-Graph adversarial probe scripts
└── docs/                  # Architecture diagram & KDA adversarial audit reports
```

---

## License

Licensed under the **Apache License 2.0** (see `python/pyproject.toml`). Vendored SM100 base templates under `kernels/sm100/_vendor/flashinfer_sm100_blockscaled/` retain their upstream Apache-2.0 `LICENSE` and `TRIM.diff`.
