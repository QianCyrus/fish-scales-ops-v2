# fish-scales-ops V2 — Benchmarking Guide, Metrics & Verified Results

[English](README.md) | [简体中文](README_zh.md) | [Back to Project README](../README.md)

This directory contains the production benchmark harnesses, A/B diff reporting tools, and empirical evaluation methodology used to compare **`fish-scales-ops` V2** (pure CuTe-DSL offline CPU-only AOT + TVM-FFI) against **`fish-scales-ops 0.3.0`** across three GPU generations: **NVIDIA H200 (`sm_90a`)**, **NVIDIA B300 (`sm_103`)**, and **NVIDIA GeForce RTX 5090 (`sm_120a`)**.

---

## 1. Background & Benchmarking Motivation

GPU kernel microbenchmarks are notoriously easy to distort unintentionally — even without malicious intent:

1. **Hot-L2 Cache Mirage**: Timing a single 10–30 MiB weight matrix inside a loop on a GPU with 60–126 MiB L2 cache measures **L2 bandwidth** rather than HBM/GDDR7 bandwidth, routinely producing bogus `> 100%` MBU numbers that collapse in real multi-layer serving.
2. **Boost-Clock Drift & Power Throttling**: Comparing two runs taken at different SM clocks (e.g., thermal boost vs sustained power cap) can invent or erase a `5–10%` speedup.
3. **Eager Launch Noise vs Serving Reality**: Production LLM/MoE serving replays kernels inside **CUDA Graphs**; eager Python loop timings conflate Python dispatch jitter with true device execution time.
4. **In-Process Import Contamination**: Importing `0.3.0` and `V2` in the same Python process risks shared global caches, allocator fragmentation, or accidental module shadowing.
5. **Silent Cache/Pointer Staling**: A fast CUDA Graph replay means nothing if mutating inputs in-place fails to propagate through captured scratch buffers or produces NaNs on edge values.

To evaluate `V2` with complete scientific honesty against `0.3.0` and upstream workloads (**GitHub Issues `#6`, `#12`, `#13`** plus full H200 Stage H4 and hardened `pytest -m perf` suites), every benchmark in this repository enforces strict **Cold-L2 rotation**, **Dual-Clock telemetry**, **subprocess provenance isolation**, and **post-timing OOD CUDA Graph mutation replay**.

---

## 2. Evaluation Metrics & Anti-Gaming Protocol

### Hardware Reference Ceilings & Measured Cold-Copy Floors

| GPU Architecture | SMs | Spec Memory BW | Measured Cold-Copy Floor | Spec FP8 / MXFP8 Peak | L2 Cache Size | Mandatory Cold-L2 Rotation Pool |
|---|---:|---:|---:|---:|---:|---:|
| **H200 SXM5** (`sm_90a`) | 132 | 4,800 GB/s HBM3e | **4,145 GB/s** (`86.4%`) | 1,979 TFLOPS @ 1980 MHz | 60 MiB | `>= 120 MiB` (`>= 2× L2`) |
| **B300 SXM6 AC** (`sm_103`) | 148 | 8,000 GB/s HBM3e | **6,330 GB/s** (`79.1%`) | 4,927.3 TFLOPS @ 2032 MHz | 126 MiB | `> 384–411 MiB` (`>= 3× L2`) |
| **RTX 5090** (`sm_120a`) | 170 | 1,792 GB/s GDDR7 | **1,515.1 GB/s** (`84.5%`) | 838.0 TFLOPS @ 2407 MHz | 96 MiB | `>= 192 MiB` (`>= 2× L2`) |

### Core Comparison Metrics

1. **Cold-L2 MBU — Spec % & Empirical Copy-Floor % (Memory-Bound Regimes)**:
   - Rotates `R >= 2` distinct weight / input / KV-cache allocations inside one CUDA Graph so `R * active_bytes >= 2×..5× L2`, dividing graph replay time by `R`.
   - `gbps = effective_bytes_moved / (graph_us * 1e-6) / 1e9`
   - `mbu_spec_pct = gbps / spec_bw_gbps * 100`
   - `mbu_copy_floor_pct = gbps / empirical_copy_floor_gbps * 100` (measures true proximity to achievable hardware copy efficiency).
   - **Strict L2-Hot Separation (`--l2-hot`)**: Single-copy (`R = 1`) timings **always** serialize `mbu_pct_dram: null` (rendered as `—`), preventing L2-resident bandwidth from masquerading as DRAM MBU.
2. **Dual-Clock MFU — Boost MFU % & Live-Clock MFU % (Compute-Bound Regimes)**:
   - `tflops = (2 * M * N * K) / (graph_us * 1e-6) / 1e12` (or summed active expert FLOPs for MoE / `4 * B * Hq * S_q * S_kv * D` causal-adjusted for Attention).
   - Reports both **Spec Boost MFU** (at datasheet boost clock) and **Live-Clock MFU** (normalized to median `nvidia-smi --query-gpu=clocks.sm` sampled during the exact timed window). `perf_report.py diff` flags any `> 30 MHz` base-vs-candidate clock drift.
3. **P2P Collective Delta Latency & BusBW (`fso.comm`, 2× RTX 5090 PHB)**:
   - Measures pure collective cost as `delta_us = total_us(combine + comm) - baseline_us(moe_combine)` across 2 processes (1 per GPU, `Exclusive_Process`-safe) on the PHB-paired GPUs (`GPU 2 + GPU 3`).
   - Tracks `algbw` & `busbw` against the `55.6 GB/s` PCIe Gen5 physical unidirectional ceiling, plus bit-exact equality between both ranks.
4. **Cold-Start & Serving CUDA-Graph Capture Latency**:
   - Wall-clock seconds from fresh process start through multi-bucket warmup and CUDA Graph capture — exposing the real deployment impact of **Zero-JIT offline AOT** vs runtime NVRTC/CUTLASS JIT.
5. **5 Anti-Gaming Invariants**:
   - **Subprocess Isolation (`--fso-path`)**: Every cell executes in a fresh worker process that asserts `fish_scales_ops.__file__` resolves under the intended `0.3.0` or `V2` tree.
   - **Interleaved Rounds & Median**: 3 interleaved rounds of `30–200` CUDA Graph replays; reports median latency to neutralize OS/GPU scheduling jitter.
   - **Post-Timing In-Place OOD Mutation Replay (`--verify-replay`)**: After timing completes, mutates **all** captured rotation slots (`0..R-1`) in-place with fresh OOD inputs (including MoE `topk_ids` & `topk_w`), replays the exact same captured CUDA Graph, verifies outputs changed, and asserts strict parity (`rel_l2 <= 1e-3`, `cos >= 0.99999`) against fresh eager execution.
   - **FP64 / Exact Dequantized Reference**: Correctness gates validate against pure FP64 / dequantized exact matmuls with per-row `max_row_rel_l2` guards so no outlier row hides behind a global cosine score.

---

## 3. Verified Results Summary (`0.3.0` vs `V2`)

### 3.1 NVIDIA GeForce RTX 5090 (`sm_120a`) — Issues `#6`, `#12` & Hardened Perf Suites

#### Issue #6A: 2× RTX 5090 (PHB) PCIe Gen5 P2P `fso.comm` vs `0.3.0` NCCL (`Qwen3.5-35B-A3B` EP=2, `H=2048`)

| Batch `M` | `0.3.0` (`combine + NCCL`) Delta | `V2` Fused `combine + P2P` Delta | Issue #6 Target | Speedup vs `0.3.0` NCCL | Notes |
|---:|---:|---:|---:|---:|---|
| `M=1` | `+5.97 µs` (`6.74 µs` tot) | **`+1.79 µs`** (`2.56 µs` tot) | `≤ 8 µs` | **`3.33×`** | Bit-exact across ranks, 0 atomics |
| `M=2` | `+5.92 µs` (`6.74 µs` tot) | **`+1.85 µs`** (`2.67 µs` tot) | `≤ 8 µs` | **`3.20×`** | Separate one-shot P2P: `+2.05 µs` (`2.89×`) |
| `M=8` | `+7.38 µs` (`8.20 µs` tot) | **`+2.25 µs`** (`3.07 µs` tot) | `≤ 8 µs` | **`3.28×`** | Separate one-shot P2P: `+2.46 µs` (`3.00×`) |
| `M=16` | `+7.69 µs` (`8.51 µs` tot) | **`+2.77 µs`** (`3.60 µs` tot) | `≤ 12 µs` | **`2.77×`** | Separate one-shot P2P: `+3.07 µs` (`2.50×`) |
| `M=32` | `+10.64 µs` (`11.51 µs` tot) | **`+4.04 µs`** (`4.92 µs` tot) | `≤ 12 µs` | **`2.63×`** | Separate one-shot P2P: `+4.35 µs` (`2.45×`) |
| `M=64` | `+15.93 µs` (`16.96 µs` tot) | **`+6.50 µs`** (`7.48 µs` tot) | `≤ 16 µs` | **`2.45×`** | Peak BusBW **`50.1 GB/s`** (`90.2%` of 55.6 GB/s PCIe Gen5) |

#### Issue #6B, Issue #12C, Attention & Quant on RTX 5090 (`sm_120a`)

| Workload / Suite | `0.3.0` | `V2 (fish-scales-ops)` | Speedup (`×`) | Efficiency |
|---|---:|---:|---:|---|
| **Issue #6B: Qwen3.5-35B-A3B EP=2 (`E_local=128`)** `M=1` | `13.91 µs` | **`12.86 µs`** | **`1.08×`** | `979 GB/s` (10/10 EP=2 wins `1.06×–1.11×`) |
| **Issue #6B: EP=2** `M=32` / `M=64` | `160.60 µs` / `223.50 µs` | **`144.91 µs`** / **`204.45 µs`** | **`1.11×`** / **`1.09×`** | **`1,693 GB/s`** (`94.5%` GDDR7 spec) |
| **Issue #6B: EP=2** `M=8192` | `308.2 TF` | **`326.7 TF`** | **`1.06×`** | `39.0%` MFU |
| **Issue #12C: `qkv_tp2 [2560×2048]`** `M=1` (`bf16 x`) | `3.92 µs` | **`3.50 µs`** | **`1.12×`** | `-59.4%` vs cuBLAS |
| **Issue #12C: `qkv_tp2 [2560×2048]`** `M=32` (`bf16 x` / `2b`) | `7.43 µs` / `5.49 µs` | **`6.16 µs`** / **`5.12 µs`** | **`1.21×`** / **`1.07×`** | Single-launch `32×64` (`-49.0%` / `-57.7%` vs cuBLAS) |
| **Issue #12C: `o_tp2 [2048×2048]`** `M=32` (`bf16 x` / `2b`) | `7.50 µs` / `4.74 µs` | **`6.18 µs`** / **`4.53 µs`** | **`1.21×`** / **`1.05×`** | Issue #12 known-issue row solved |
| **Issue #12C: 48L TP2 Decode** `M=1` (`bf16 x`) | `332.5 µs` | **`308.4 µs`** | **`1.08×`** | `-59.9%` vs cuBLAS (`768.7 µs`) |
| **Issue #12C: 48L TP2 Decode** `M=32` (`bf16 x` / `prod` / `2b`) | `716.8 / 623.4 / 490.7 µs` | **`592.6 / 542.6 / 463.2 µs`** | **`1.21× / 1.15× / 1.06×`** | `-38.6% / -43.8% / -52.0%` vs cuBLAS (`965.0 µs`) |
| **Dense Perf**: `decode_bf16x_16x2560x4096` / `prefill 4096³` | `10.9 µs` / `225.1 µs` | **`9.94 µs`** / **`212.6 µs`** | **`1.10×`** / **`1.06×`** | `1,109 GB/s` / **`646.5 TF` (`77.1%` MFU)** |
| **MXFP8 Attention**: `decode B=1 KV=4096 D=256` | `47.1 µs` | **`16.82 µs`** | **`2.80×`** | `decode B=16 D=256`: **`1,589 GB/s` (`88.7%` spec)** |
| **MXFP8 Attention**: `paged_prefill D=128` / `prefill D=256` | `204.2 TF` / `278.9 TF` | **`371.7 TF`** / **`384.9 TF`** | **`1.82×`** / **`1.38×`** | Zero `0x7F` tail NaN, unfolded softmax |
| **Quantization**: `q128x128 [16384×4096]` | `820.9 µs` (`245 GB/s`) | **`177.5 µs`** (`1,135 GB/s`) | **`4.63×`** | `74.9%` Copy-Floor MBU |

---

### 3.2 NVIDIA B300 SXM6 AC (`sm_103`) — Issues `#12` & `#13` + Hardened Perf Suites

#### Issue #13: Full 34-Workload MoE Suite (`fso.moe.layer`)

| Sub-Suite | Win Rate vs `0.3.0` | Representative `0.3.0` → `V2` Highlights | Peak Efficiency |
|---|---:|---|---|
| **Table 13A: Family B Uniform** (`E=128, H=2048, I=768`, `M=1..8192`) | **10 / 13 wins** (`1.02×–1.09×`) | `M=64`: `101.40 →` **`97.78 µs`** (`1.04×`); `M=1280` (ptr-array): `157.32 →` **`144.57 µs`** (**`1.09×`**); `M=2048`: `188.02 →` **`176.49 µs`** (**`1.07×`**) | **`6,032 GB/s`** (`95.3%` Copy-Floor MBU), **`876.1 TF`** (`M=2048`) |
| **Table 13B: Skewed Zipf** (`s=0.451` & `s=1.2`) | **6 / 7 wins** (`1.02×–1.10×`) | `zipf:1.2 M=1024`: `150.72 →` **`136.96 µs`** (**`1.10×`**); `zipf:0.451 M=2048`: `184.57 →` **`170.32 µs`** (**`1.08×`**) | **`907.8 TF`** (`zipf:0.451 M=2048`), **`5,999 GB/s`** (`M=64`) |
| **Table 13C: Padded Buckets** (`8\|1` .. `512\|128`) | Lower pad overhead at large buckets | `512\|1`: `21.89 µs (+35.0% pad) →` **`21.54 µs (+22.7% pad)`** (`1.02×`); `512\|128`: `109.10 →` **`106.78 µs`** (`1.02×`); `64\|16`: **`68.35 µs`** (`1.02×`) | Compact routing skips padded `-1` rows cleanly |
| **Table 13D: `B_ep2` (`E_local=64`) & Family C (`E=256`)** | **3 / 4 wins** (`1.02×–1.25×`) | `B_ep2 M=1024`: `95.99 →` **`77.07 µs`** (**`1.25×`**, `502.8 TF`); Fam C `M=256`: **`136.89 µs`** (`1.02×`); Fam C `M=2048`: **`183.97 µs`** (**`1.07×`**) | **`5,883 GB/s`** (Fam C `M=256`) |

#### Issue #12A & #12B: B300 Full 195-Linear Audio Tower, 48L LLM Decode, Quant & Cold-Start

| Workload | `0.3.0` | `V2 (fish-scales-ops)` | Speedup (`×`) | Notes |
|---|---:|---:|---:|---|
| **Table 12A: 195L Audio Tower** `M=1079` recommended (`229k`) | `1,553.8 µs` (`-20.1%` vs bf16) | **`1,521.2 µs`** (`-21.7%` vs bf16) | **`1.02×`** | Double-buffered `cp.async` swizzled `sRes` saved `-71.2 µs` |
| **Table 12A: 195L Audio Tower** `M=1079` `producer_ln` (`164k`) | `1,401.5 µs` | **`1,419.2 µs`** (`-27.0%` vs bf16) | `0.99×` | Saved `-72.6 µs` vs unbuffered `ldg128` |
| **Table 12A: 195L Audio Tower** `M=533` `direct_bf16` / `combo` | `1,530.8 / 1,162.6 µs` | **`1,507.6 / 1,171.4 µs`** | **`1.02×`** / `0.99×` | `direct_bf16` wins `5/6` `M` points (`1.01×–1.02×`) |
| **Table 12A: 195L Audio Tower** `M=78 / 117` `old_chain` (`681k`) | `1,787.7 / 1,795.0 µs` | **`1,697.3 / 1,700.1 µs`** | **`1.05× / 1.06×`** | Fast standalone MXFP8 quant + GEMM |
| **Table 12B: 48L LLM Decode (`bf16 x`)** `M=1 / 16 / 48 / 64` | `513.5 / 546.9 / 610.7 / 615.6 µs` | **`506.3 / 531.4 / 582.2 / 594.6 µs`** | **`1.01×–1.05×`** | `o M=48`: **`6.16 µs` (`1.06×`)**; `qkv M=64`: **`5.99 µs` (`1.05×`)** |
| **Table 12B: `qkv M=2048` / `o M=48, 64, 8192` (`2b`)** | `21.19 / 5.01 / 5.01 / 54.12 µs` | **`20.60 / 4.86 / 4.87 / 53.50 µs`** | **`1.01×–1.03×`** | `o M=2048` (`2b`): improved `20.39 →` **`15.85 µs`** (`+28.6%` faster) |
| **Quantization**: `q128x128 [16384×4096]` | `979.9 µs` (`205 GB/s`) | **`107.7 µs`** (`1,869 GB/s`) | **`9.10×`** | Pure CuTe-DSL vectorized kernel |
| **Cold-Start**: first `fso.dense.linear` call | `~30–40 s` (runtime JIT) | **`617.5 ms`** (`dlopen`) | **`~50–65×`** | Zero runtime NVRTC / CUTLASS compilation |

---

### 3.3 NVIDIA H200 SXM5 (`sm_90a`) — Stage H4 Full Sign-Off

Full reports in [docs/h4_sm90_report.md](../docs/h4_sm90_report.md) and [docs/hack-audit-sm90.md](../docs/hack-audit-sm90.md):

| Domain | Win Rate / Summary vs `0.3.0` | Highlight Measurements |
|---|---|---|
| **MoE E2E (All 9 Official Suites, 139 cells)** | **129 / 139 wins (`92.8%`)**, **`-3.27%` geomean**, **9/9 suites win** | `fso_30a3 M=64`: **`3,978.5 GB/s` (`96.0%` Copy-Floor MBU)**; `M=8192`: **`662.4 TF`** (`-11.4%`) |
| **Dense (`dense_A` / `dense_B` / `dense_C`)** | `63/95`, `24/34`, `71/102` wins (`-1.94%`..`-3.51%` med) | `cubic_4096`: **`1,397 TFLOPS` (`70.6%` MFU)**; `dense_A`: **`3.17 TB/s`** (`76.4%` CF-MBU) |
| **Quant & MoE Glue (60 micro-shapes)** | **`1.04×`** geomean speedup | `moe_topk` **`1.224×–1.613×`**, `silu_chunk_mul_quantize_1x128_sorted` **`1.036×–1.212×`** |
| **Cold-Start Serving Capture (12 buckets)** | **Zero Runtime JIT** | Dense 12-bucket capture: **`0.75 s`** vs `26.61 s` (**`35.5×`**); MoE 12-bucket: **`0.90 s`** vs `3.07 s` (**`3.41×`**) |

---

### 3.4 Honest Attribution of Remaining `< 1.0×` Micro-M Cells

In keeping with strict engineering transparency, a small subset of ultra-low-latency cells on B300 (`sm_103`) sit in the `0.91×–0.96×` range relative to `0.3.0`'s hand-specialized C++ CUTLASS kernels:
- **B300 Audio Tower `M=78..364` `producer_ln` (`0.92×–0.96×`) & LLM `qkv`/`o` `M=1..32` `2b` (`0.90×–0.96×`)**: Each kernel executes in only `3.7–4.8 µs`; the remaining `~0.2–0.3 µs/layer` gap comes from fixed TMA/cluster epilogue setup latency (multiplied across 164 graph nodes ≈ `35–50 µs`). Double-buffered `cp.async` `sRes` already eliminated the `+3.3..+3.6 µs/layer` stall and flipped `M=1079` recommended combo (`1.02×`) and `M=533/1079` `direct_bf16` (`1.01×–1.02×`) into wins, while `V2` eliminates `30–40 s` of runtime JIT and wins decisively on MoE (`1.02×–1.25×`) and `q128×128` (`9.10×`).
- **B300 `s8` Split-K Pruning**: Cold-L2 A/B testing proved 8-CTA DSMEM clusters (`cluster=(1,1,8)`) are strictly Pareto-dominated by `s4` (`7.07 µs` vs `4.23 µs` at `o M=1`) due to 7-peer DSMEM reduction latency; all 8 `s8` kernels were honestly pruned rather than shipped.

---

## 4. Benchmark Scripts & How to Run

### Scripts in `bench/`

| File | Target | Purpose |
|---|---|---|
| [run_perf_sm120.py](run_perf_sm120.py) | RTX 5090 (`sm_120a`) | Full 5-suite (`quant`, `dense`, `cubic`, `moe`, `attention`) Cold-DRAM MBU & Dual-Clock MFU harness with `--fso-path` isolation, `--verify-replay`, and live SM clock telemetry |
| [perf_report.py](perf_report.py) | CPU-only (zero PyTorch) | Renders Markdown summary tables and side-by-side `0.3.0` vs `V2` A/B diff tables with per-suite geomeans, `> 30 MHz` clock-drift alerts, and `--fail-regression` CI gates |
| [bench_p2p_comm_5090.py](bench_p2p_comm_5090.py) | 2× RTX 5090 (`PHB`, GPUs 2,3) | Issue #6 2-process CUDA-Graph head-to-head benchmark: `fso.comm` fused & separate P2P vs NCCL (`M=1..64` + prefill) with bit-exact rank checks & 107-collective step rollup |
| [bench_qwen35_35a3_5090_tp2.py](bench_qwen35_35a3_5090_tp2.py) | 1× / 2× RTX 5090 (`sm_120a`) | End-to-end `Qwen3.5-35B-A3B` (40 layers: 10 Full-Attn + 30 Gated DeltaNet) TP=2 / EP=2 Cold-L2 benchmark + step-time rollup |
| [bench_moe_ep.py](bench_moe_ep.py) | RTX 5090 / B300 | Single-layer MXFP4A8 MoE comparing FSO P2P, NCCL and optional DeepEP with fresh routing on graph replay |

<a id="moe-p2p-5090"></a>

### Experimental MoE AllGather on two RTX 5090s

`--methods fso-p2p` requires two distinct NVIDIA GeForce RTX 5090 GPUs (SM120) on one host with bidirectional PCIe peer access. This experiment has a separate build. Explicit selection on an unsupported pair fails, and all default FSO paths remain unchanged. The forward graph contains only the [custom AllGather](p2p_5090.cu), `fso.moe.layer` and `fso.comm.reduce_scatter`. NCCL handles initialization, synchronization, validation and control methods outside this graph.

These commands work without DeepEP. Run from the repository root. On shared hosts submit the CPU build and the two GPU tests separately through the queue. The shared 5090 pair is cards 2 and 3. The one-time build needs nvcc with `sm_120a` support, a loadable CUDA runtime and `nm`. It verifies the dynamic symbol and resolves the launcher from Python before publishing `bench/libp2p_5090.so`. The FSO wheel includes the [Python interface](../python/fish_scales_ops/comm/ep2_5090.py). The shared library stays separate. Use the full SM120 FSO AOT package from this revision.

```bash
CUDA_VISIBLE_DEVICES="" bash bench/build_p2p_5090.sh

python -m torch.distributed.run --standalone --nproc-per-node=2 bench/p2p_5090.py \
  --negative-checks --m 1 127 128 129 257 1024 1025 4096 --replays 12 --cycles 2

FSO_COMM_MAX_SPIN=100000000 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  bench/bench_moe_ep.py --methods replica nccl packed fso-rs fso-p2p \
  --mode graph --routes uniform local --m 1 8 32 64 128 256 1024 4096 \
  --cold --slots 4 --samples 32 --phases --strict-shards --output runs/bench/p2p_5090.jsonl
```

**Using the Python API.** Launch two processes with exactly the same two GPUs visible in the same order. On each rank call `torch.cuda.set_device(local_rank)` and initialize the default two-rank process group before entering the context. Rank 0 owns experts 0–127 and rank 1 owns 128–255. Supply your rank's packed weights and scales for 128 MXFP4A8 experts with hidden size 2048 and intermediate size 512. The library loads on context entry. Import and construction require no GPU initialization.

```python
import fish_scales_ops as fso
from fish_scales_ops.comm.ep2_5090 import MoeEP2

experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
with MoeEP2(max_tokens=4096, library="bench/libp2p_5090.so") as ep:
    output = ep.layer(hidden, experts, topk_ids, topk_w)
```

To run individual stages, replace the body of the context with the following calls.

```python
    x, ids, weights = ep.dispatch(hidden, topk_ids, topk_w)
    partial = fso.moe.layer(x, experts, ids, weights)
    output = ep.combine(partial)
```

**Input contract.** Both ranks use the same per-GPU capacity `max_tokens`, call order and batch size `1 ≤ M ≤ max_tokens`. The three inputs are contiguous, 16-byte aligned CUDA tensors with BF16 activations `[M,2048]`, int32 global expert IDs `[M,8]` and FP32 probabilities `[M,8]`. Dispatch produces `2M` rows in rank order. It subtracts the local expert offset, sets remote IDs to `-1` and preserves probability bits. FSO weights the FC2 results once. Combine sums the two weighted BF16 `[2M,2048]` partials and returns this source's BF16 `[M,2048]` rows.

**Traffic.** `M` always counts tokens per GPU, so the pair processes `2M`. Under `local`, `t = round(M / 5)` rows per source need remote experts. The remote fraction is `t/M` for tokens and `t/(2M)` for assignments. At `M=64`, 13/64 tokens (20.31%) and 52/512 assignments (10.16%) touch the other GPU. Uniform routing reaches the remote GPU with probability `1 − C(128,8)/C(256,8)`, about 99.65%. AllGather sends 4,160 bytes per row and ReduceScatter returns 4,096. Excluding synchronization flags, both distributions send `8,256 × M` payload bytes per GPU, or 16.125 MiB at `M=2048`. Link traffic grows linearly even when most experts are local.

**Lifetime.** The AllGather and ReduceScatter have independent FSO CUDA IPC workspaces. Enter and exit collectively outside graph capture. Use one ordered stream per context, warm up each shape before capture and finish all replays before exiting. Close before destroying the process group. A failed distributed exchange requires restarting both workers.

**Checks.** The [standalone test](p2p_5090.py) mutates all inputs and saves each replay output before checking its bytes, then repeats communicator creation and destruction. `--negative-checks` first tests a missing library on one rank, initialization during capture, invalid shapes, a second stream and subsequent valid calls. Outside timing, `--strict-shards` checks each sharded method against the same experts with three NCCL AllGathers. Both ranks fail on any BF16 bit difference across all rotated inputs, changed routing and post-timing checks. Compare `packed` with `fso-rs` for the return path and `fso-rs` with `fso-p2p` for dispatch.

### Comparing two-source MoE inference paths

[bench_moe_ep.py](bench_moe_ep.py) times a single routed layer from BF16 inputs, int32 expert IDs and FP32 probabilities to BF16 results on the source GPUs. Each source contributes a different batch of `M` tokens. All methods process `2M` tokens in total with identical seeded inputs and packed E2M1 weights. The layer uses 256 experts, top-8 routing, hidden size 2048, SwiGLU intermediate size 512 and native MXFP4A8. The benchmark prepares experts and computes top-k selections before timing.

| Method | Computation and communication |
|---|---|
| `single` | One GPU runs all 256 experts on the concatenated inputs from both sources. Launch one Python process. |
| `replica` | Two GPUs each run a full 256-expert copy on their own `M` tokens. |
| `nccl` | Three AllGathers collect activations, IDs and probabilities. Each rank masks remote IDs to `-1`, evaluates its 128 experts and calls ReduceScatter with SUM. |
| `packed` | One AllGather carries all three tensors packed as int32 words. Packing, unpacking, materializing contiguous tensors and subtracting the local expert offset are timed. FSO skips out-of-range IDs. ReduceScatter sums the partials. |
| `fso-rs` | Same packed NCCL AllGather and FSO layer as `packed`. On a pair of SM120 GPUs with peer access, replace only ReduceScatter with `fso.comm.reduce_scatter`. The CUDA IPC communicator and data self-test run before timing. |
| `fso-p2p` | Opt-in experiment for two RTX 5090s. A CUDA IPC AllGather produces separate activations, local IDs and original probabilities for FSO MoE and ReduceScatter. See [build and validation](#moe-p2p-5090). |
| `deepep` | DeepEP 2.6 dispatches one row per token per participating rank. Each rank uses the GPU receive count to mask uninitialized capacity rows, runs its 128 experts and combines partials with the current handle. |
| `deepep-sync` | DeepEP waits for exact receive sizes on the CPU. This path requires `--mode eager`. |

The following controls use PyTorch, NCCL and FSO. Launch each command separately from the repository root. On shared hosts use the shared GPU queue and preserve the GPU visibility it sets. Pass `--methods` explicitly. Omitting it selects `nccl deepep` by default.

```bash
# Two GPUs, without DeepEP or the separate RTX 5090 shared library
python -m torch.distributed.run --standalone --nproc-per-node=2 bench/bench_moe_ep.py \
  --methods replica nccl packed --mode graph --routes uniform local \
  --m 1 8 32 64 128 256 1024 --cold --slots 4 --samples 32 \
  --phases --check-shards --output runs/bench/ep2.jsonl

# One GPU, matching the two-rank experiment's seed, routes and tokens per source
python bench/bench_moe_ep.py --methods single --routes uniform local \
  --m 1 8 32 64 128 256 1024 --cold --slots 4 --samples 32 --output runs/bench/single.jsonl
```

To include [upstream DeepEP 2.6](https://github.com/deepseek-ai/DeepEP/tree/091d508330867de3e77c00c2c1afda14bb6e1219) in a compatible environment, add `deepep` to the two-GPU command’s `--methods` list. The driver checks for one two-GPU NVLink domain.

- **Routing.** `uniform` selects eight distinct experts from all 256. In `local`, each source sends `round(M / 5)` tokens to four experts on each GPU. Other tokens select eight experts on the source GPU. At `M=1`, the local case stays entirely on its source. The per-source `traffic` fields give measured mean counts and fractions per call. A token can touch both destinations.
- **Correctness.** Each forward computes a fresh dispatch layout. FSO applies the original probability once after FC2. DeepEP sums those weighted partials. Exact checks cover the dispatched source data, local IDs, probabilities and an identity round trip that returns one copy per participating destination. The driver also changes activations and routing at the same addresses before and after timing. It compares results in FP32 against the BF16 output of a full FSO layer on the same source input. Global relative L2 must be at most 1% and every row at most 2%, allowing for BF16 rounding on each shard. This comparison isolates integration errors and shares the FSO arithmetic. `--check-shards` records BF16 bit differences against the three-gather NCCL result for fixed and changed inputs. This comparison records bit differences and enforces the same numerical thresholds. `--comm-only` includes the ID conversions and identity probe in the total.
- **Timing.** CUDA events bracket the full forward after initialization, JIT, warmup and optional graph capture. The driver takes the slower rank's mean time for each sample, then reports the first measured sample, median, p90 and p99 in microseconds. The first sample already has warmup. By default warm runs repeat one input ten times per sample, so their percentiles describe batch means. The `--iters` option controls that count. `--num-sms 0` uses DeepEP's own estimate. Even positive values set the main dispatch and combine kernels' SM count. The upstream copy and reduction epilogues can use all SMs.
- **Cache state.** `--cold` defaults to one call per sample. Before each timed call, the driver reads and writes a separate buffer three times the reported L2 capacity, copies the next input slot and waits on the current stream for a one-word NCCL AllReduce across ranks. These operations are outside the event pair. The JSONL records `eviction_bytes` and `slots`. This induces cache pressure without proving a specific cache miss rate. Treat these results as isolated layer latencies. The driver does not report DRAM bandwidth utilization or control clock frequency.
- **Output.** `--output` appends a self-contained line per completed case. `timing.total` includes routing conversions, communication and local computation. `--phases` separately times dispatch, local computation and combine with the first slot fixed, including in cold mode. Only the isolated combine measurement holds a fixed dispatch handle. The independently measured phase latencies need not add up to the full forward. `torch_nccl_version` identifies PyTorch's compile-time headers and `nccl_runtime` queries the loaded library.

### Quick Start Commands

```bash
# 1. Dry-run planned RTX 5090 cells (CPU-only)
python3 bench/run_perf_sm120.py --suites quant,dense,moe,attention,cubic --cold-dram --l2-hot --list

# 2. Run Cold-DRAM + Replay-Verified benchmark for 0.3.0 and V2 (wrap in cluster GPU lock!)
python3 bench/run_perf_sm120.py --fso-path /path/to/fso-030/python \
  --suites quant,dense,moe,attention,cubic --cold-dram --verify-replay --out /tmp/sm120_030.jsonl
python3 bench/run_perf_sm120.py --fso-path ./python \
  --suites quant,dense,moe,attention,cubic --cold-dram --verify-replay --out /tmp/sm120_v2.jsonl

# 3. Render GitHub Markdown A/B Diff + CI Regression Gate (CPU-only)
python3 bench/perf_report.py diff /tmp/sm120_030.jsonl /tmp/sm120_v2.jsonl --markdown --fail-regression 0.98

# 4. Run 2-GPU PCIe Gen5 P2P Comm Benchmark (on PHB-paired GPUs)
PYTHONPATH=python python3 bench/bench_p2p_comm_5090.py

# 5. Run Multi-Arch Hardened Pytest Perf Suites (H200 / B300 / RTX 5090)
pytest -m perf -v -s --fso-030-path /path/to/fso-030/python
```

---

## 5. Workload Matrix & Per-Cell JSONL Schema (`run_perf_sm120.py`)

| Suite | Workloads Covered |
|---|---|
| `quant` | `q128x128`, `q1x128_packed`, `q1x32_packed`, `silu_chunk_mul_quantize_1x32` at `4096×4096` / `4096×8192` (`l2_hot`) and `16384×4096` / `16384×8192` rotated `>= 388 MiB` (`cold_dram`) |
| `dense` | Decode small-M (`bf16x` & `2b`): `(1,2560,4096)`, `(1,6144,2560)`, `(4,2560,9728)`, `(16,2560,4096)`, `(1,19456,2560)`, `(32,2560,9728)`; Prefill (`mxfp8` & `linear_quantized`): `(512,19456,2560)`, `(1024,4096,4096)`, `(2048,6144,2560)`, `(4096,4096,4096)` |
| `cubic` | Peak-MFU square sweep `M=N=K in {1024, 2048, 4096, 6144, 8192}` (`mxfp8` & `bsfp8`) |
| `moe` | Family B (`Qwen3-30B-A3B`: `E=128, topk=8, H=2048, I=768`) `M in {1, 8, 64, 512, 4096}`; Family C (`Qwen3.5-35B-A3B`: `E=256, topk=8, H=2048, I=512`) `M in {1, 16, 64, 512, 2048}` |
| `attention` | Contiguous prefill `B=4, S=2048, Hq=32, Hkv=8, D in {64,128,256}`; Paged prefill `Q=512, KV=2048, D=128, ps=64`; Paged decode `B=16, KV=4096, ps=64, D in {128,256}` |

Each JSONL output starts with a `{"kind": "meta", ...}` provenance header followed by one JSON record per cell:

```json
{
  "suite": "dense",
  "cell": "decode_bf16x_16x2560x4096",
  "cache_regime": "cold_dram",
  "graph_us": 9.94,
  "tflops": 33.75,
  "mfu_pct_2407": 4.03,
  "gbps": 1109.2,
  "mbu_pct_dram": 61.90,
  "sm_clock_mhz": 2467.0,
  "replay_ok": true,
  "git_commit": "ad53c8b"
}
```
