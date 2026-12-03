# RTX 5090 (`sm_120`) MFU & Cold-DRAM MBU Benchmark Kit

Production benchmark and A/B diff suite for comparing `fish-scales-ops` (`V2`) against `fish-scales-ops 0.3.0` on NVIDIA GeForce RTX 5090 (`sm_120`, 170 SMs).

## Reference Ceilings & Measurement Rigor

| Metric | RTX 5090 (`sm_120`) Ceiling | Formula |
|---|---|---|
| Dense FP8 / MXFP8 Tensor Core (2407 MHz) | **838.0 TFLOPS** | `mfu_pct_2407 = (tflops / 838.0) * 100` |
| GDDR7 DRAM Bandwidth | **1792.0 GB/s** | `mbu_pct_dram = (gbps / 1792.0) * 100` (`cold_dram` only) |
| L2 Cache Size | **96 MiB** (`100,663,296 B`) | Cold pool target `>= max(160 MiB, 2 * L2) = 192 MiB` |

### Anti-Hack Invariants
1. **True Cold-DRAM Rotation (`--cold-dram`, default)**: rotates weight / input / KV-cache pools across `R >= 2` distinct GPU allocations spanning `>= max(160 MiB, 2 * L2)` (`192 MiB` on RTX 5090) inside a single CUDA Graph and divides replay time by `R`. For `quant`, all `R` output buffers are also retained during capture so both reads and writes miss L2.
2. **Strict L2-Hot Separation (`--l2-hot`)**: runs single-copy (`R = 1`) CUDA Graph replay and **always** records `mbu_pct_dram: null` (rendered as `—` in `perf_report.py`), so L2-resident bandwidth is never misreported as GDDR7 DRAM MBU.
3. **Post-Timing CUDA Graph Replay Verification (`--verify-replay`)**: after timing completes, mutates captured input buffers **in-place** with fresh random data (including MoE `topk_ids` and `topk_w`), replays the exact same captured graph, asserts the output genuinely changed (defeating cached-output / stale-pointer bugs), and asserts strict elementwise parity against fresh eager execution.
4. **Live SM Clock Sampling**: samples `nvidia-smi --query-gpu=clocks.sm` during every cell's timed replay window and records median `sm_clock_mhz`; `perf_report.py diff` warns if median base vs candidate SM clock drifts by `> 30 MHz`.
5. **Subprocess Isolation & Strict `--fso-path` Pinning**: every cell runs in a fresh worker process with `PYTHONPATH=<fso-path>` and verifies `fish_scales_ops.__file__` resolves under `--fso-path`. Works identically on `fish-scales-ops V2` (`./python`) and `0.3.0` (`/home/aniya/fso-030-kit/python`).

---

## Quick Start on RTX 5090

> **Cluster lock protocol**: Always inspect running locks first (`ps -ef | grep -iE 'flock|\.lock|/locks|gpulock' | grep -v grep`) and yield to other users. Wrap GPU runs with both `flock` (visible lock path in `ps -ef`) and `~/bin/gpulock`.

### 1. Dry-run / Inspect Planned Cells (CPU-only, no GPU lock needed)

```bash
python3 bench/run_perf_sm120.py --suites quant,dense,moe,attention,cubic --cold-dram --l2-hot --list
```

### 2. Benchmark `0.3.0` Baseline (RTX 5090, single card via `flock` + `~/bin/gpulock`)

```bash
LOCK=/home/locks/gpu.lock; [ -w /home/locks ] || [ -e "$LOCK" ] || LOCK=/home/aniya/locks/gpu.lock
flock "$LOCK" ~/bin/gpulock "bench-fso-030" --gpus 2 -- \
  /home/aniya/issue6/rootfs/opt/venv/bin/python bench/run_perf_sm120.py \
  --fso-path /home/aniya/fso-030-kit/python \
  --suites quant,dense,moe,attention,cubic \
  --cold-dram --verify-replay \
  --out /tmp/sm120_030.jsonl
```

### 3. Benchmark `fish-scales-ops` V2 Candidate (same protocol, identical cells)

```bash
LOCK=/home/locks/gpu.lock; [ -w /home/locks ] || [ -e "$LOCK" ] || LOCK=/home/aniya/locks/gpu.lock
flock "$LOCK" ~/bin/gpulock "bench-fso-v2" --gpus 2 -- \
  /home/aniya/issue6/rootfs/opt/venv/bin/python bench/run_perf_sm120.py \
  --fso-path ./python \
  --suites quant,dense,moe,attention,cubic \
  --cold-dram --verify-replay \
  --out /tmp/sm120_v2.jsonl
```

To record **both** cold-DRAM and L2-hot graph numbers in one pass (including `4096x4096` L2-hot quant alongside `16384x4096` cold-DRAM quant), pass both flags:

```bash
flock "$LOCK" ~/bin/gpulock "bench-fso-v2-both" --gpus 2 -- \
  /home/aniya/issue6/rootfs/opt/venv/bin/python bench/run_perf_sm120.py \
  --fso-path ./python \
  --suites quant,dense,moe,attention,cubic \
  --cold-dram --l2-hot --verify-replay \
  --out /tmp/sm120_v2_both.jsonl
```

### 4. Generate Markdown Summary & A/B Diff Tables (CPU-only)

```bash
# Single-run summary
python3 bench/perf_report.py summary /tmp/sm120_v2.jsonl --markdown

# Side-by-side 0.3.0 vs fish-scales-ops V2 GitHub Markdown diff with per-suite geomeans
python3 bench/perf_report.py diff /tmp/sm120_030.jsonl /tmp/sm120_v2.jsonl --markdown

# Filter to one suite or cold_dram regime only, with CI regression gate (>= 0.98x)
python3 bench/perf_report.py diff /tmp/sm120_030.jsonl /tmp/sm120_v2.jsonl \
  --suite dense,moe --regime cold_dram --fail-regression 0.98
```

---

## Workload Matrix

| Suite | Workloads Covered |
|---|---|
| `quant` | `q128x128`, `q1x128_packed`, `q1x32_packed`, `silu_chunk_mul_quantize_1x32` at `4096x4096` / `4096x8192` (`l2_hot`) and `16384x4096` / `16384x8192` rotated `>= 388 MiB` (`cold_dram`) |
| `dense` | **Decode small-M** (`bf16x` & `2b`): `(1,2560,4096)`, `(1,6144,2560)`, `(4,2560,9728)`, `(16,2560,4096)`, `(1,19456,2560)`, `(32,2560,9728)`; **Prefill** (`mxfp8` & `linear_quantized`): `(512,19456,2560)`, `(1024,4096,4096)`, `(2048,6144,2560)`, `(4096,4096,4096)` |
| `cubic` | Peak-MFU square sweep `M=N=K in {1024, 2048, 4096, 6144, 8192}` for both `mxfp8` and `bsfp8` |
| `moe` | **Family B** (`Qwen3-30B-A3B`: `E=128, topk=8, H=2048, I=768`) at `M in {1, 8, 64, 512, 4096}`; **Family C** (`Qwen3.5-35B-A3B`: `E=256, topk=8, H=2048, I=512`) at `M in {1, 16, 64, 512, 2048}` |
| `attention` | **Contiguous prefill**: `B=4, S=2048, Hq=32, Hkv=8`, `D in {64, 128, 256}` causal + `D=128` non-causal; **Paged prefill**: `B=4, Q=512, KV=2048, Hq=32, Hkv=8, D=128, ps=64`; **Paged decode**: `B=16, KV=4096, Hq=32, Hkv=8, ps=64`, `D in {128, 256}` (`134 MB` / `268 MB` KV pool) |

---

## Per-Cell JSONL Schema

Each output file starts with a `{"kind": "meta", ...}` record followed by one JSON object per cell:

```json
{
  "suite": "dense",
  "cell": "decode_bf16x_1x2560x4096",
  "cache_regime": "cold_dram",
  "graph_us": 8.42,
  "tflops": 2.491,
  "mfu_pct_2407": 0.30,
  "gbps": 1285.14,
  "mbu_pct_dram": 71.72,
  "sm_clock_mhz": 2400.0,
  "replay_ok": true,
  "git_commit": "a2f2334"
}
```

Additional audit fields (`rotations`, `pool_bytes`, `flops`, `nbytes`, `us_rounds`, `iters`, `sm_clock_samples`, `replay_exact`) are included on every cell record for provenance verification.
