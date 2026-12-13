# fish-scales-ops V2 — 基准评测背景、指标体系与全平台实测结果

[English](README.md) | [简体中文](README_zh.md) | [返回项目主 README](../README_zh.md)

本目录存放用于将 **`fish-scales-ops` V2**（纯 CuTe-DSL 离线纯 CPU AOT + TVM-FFI）与 **`fish-scales-ops 0.3.0`** 进行严格同机对照的生产级基准测试框架、A/B 差异报表工具，并汇总横跨三代 NVIDIA GPU——**H200（`sm_90a`）**、**B300（`sm_103`）**、**RTX 5090（`sm_120a`）**——的完整实测结果。

---

## 1. 评测背景与动机（Background）

GPU 底层算子的微基准评测极易在无意间失真，常见陷阱包括：

1. **热 L2 缓存假象**：在拥有 60–126 MiB L2 缓存的现代 GPU 上反复循环测单个 10–30 MiB 权重矩阵，测出来的其实是 **L2 带宽** 而非 HBM/GDDR7 显存带宽，经常出现 `> 100%` 的虚假 MBU，一旦放进多层大模型推理便原形毕露。
2. **SM 频率漂移与功耗降频**：基准组与候选组若运行在不同 SM 频率下（如冷机睿频 vs 持续功耗墙），会凭空制造或掩盖 `5–10%` 的性能差异。
3. **Eager 发射抖动脱离生产形态**：真实大模型推理均运行在 **CUDA Graph** 内，单纯的 Python 循环计时会把宿主侧调度开销与真实 GPU 算力混为一谈。
4. **同进程导入污染**：在同一 Python 进程中先后导入 `0.3.0` 与 `V2`，极易引发全局缓存串扰、分配器碎片或模块遮蔽。
5. **只测速度不验 Replay 正确性**：如果 CUDA Graph 捕获了陈旧 scratch 指针或静态缓冲，哪怕 replay 再快也会在真实请求输入变化时静默错算。

为客观评估 `V2` 相对 `0.3.0` 的真实收益（直接对齐上游 **GitHub Issue `#6`、`#12`、`#13`**、H200 Stage H4 官方套件及硬化 `pytest -m perf`），本仓库强制实行 **冷 L2 权重轮换**、**双时钟 MFU 遥测**、**子进程物理隔离** 与 **计时后原地 OOD 篡改 CUDA Graph Replay 复验**。

---

## 2. 对比指标体系与反作弊协议

### 三代 GPU 硬件理论上限与同机实测冷拷贝基线（Cold-Copy Floor）

| GPU 架构 | SM 数 | 标称显存带宽 | 实测冷拷贝基线 (Copy Floor) | 标称 FP8 / MXFP8 算力 | L2 缓存 | 强制冷 L2 轮换池下限 |
|---|---:|---:|---:|---:|---:|---:|
| **H200 SXM5**（`sm_90a`） | 132 | 4,800 GB/s HBM3e | **4,145 GB/s**（`86.4%`） | 1,979 TFLOPS @ 1980 MHz | 60 MiB | `>= 120 MiB`（`>= 2× L2`） |
| **B300 SXM6 AC**（`sm_103`） | 148 | 8,000 GB/s HBM3e | **6,330 GB/s**（`79.1%`） | 4,927.3 TFLOPS @ 2032 MHz | 126 MiB | `> 384–411 MiB`（`>= 3× L2`） |
| **RTX 5090**（`sm_120a`） | 170 | 1,792 GB/s GDDR7 | **1,515.1 GB/s**（`84.5%`） | 838.0 TFLOPS @ 2407 MHz | 96 MiB | `>= 192 MiB`（`>= 2× L2`） |

### 核心对比指标定义

1. **冷 L2 访存带宽利用率 — 标称 MBU % & 拷贝基线 MBU %（访存受限区间）**：
   - 在单张 CUDA Graph 内轮换 `R >= 2` 份互不重叠的权重/输入/KV 缓冲池，确保 `R * active_bytes >= 2×..5× L2`，总耗时除以 `R`。
   - `gbps = effective_bytes_moved / (graph_us * 1e-6) / 1e9`
   - `mbu_spec_pct = gbps / spec_bw_gbps * 100`
   - `mbu_copy_floor_pct = gbps / empirical_copy_floor_gbps * 100`（衡量距同机物理可达带宽极限的真实差距）。
   - **严格区分热 L2 模式（`--l2-hot`）**：单份缓冲（`R = 1`）强制将 `mbu_pct_dram` 记录为 `null`（报表渲染为 `—`），杜绝把热 L2 带宽误报为显存 MBU。
2. **双时钟算力利用率 — 睿频 MFU % & 实时频率 MFU %（算力受限区间）**：
   - `tflops = (2 * M * N * K) / (graph_us * 1e-6) / 1e12`（MoE 按激活专家有效 FLOPs 计算，Attention 按因果掩码修正计算）。
   - 计时窗口内通过 `nvidia-smi --query-gpu=clocks.sm` 实时采样 SM 频率中位数，同步报告**标称睿频 MFU**与**实时频率 MFU**；`perf_report.py diff` 对 `> 30 MHz` 频偏自动报警。
3. **双卡 P2P 集合通信净增延迟与 BusBW（`fso.comm`，2× RTX 5090 PHB）**：
   - 双进程（每卡 1 进程，兼容 `Exclusive_Process`）在同 PHB 桥接卡对（`GPU 2 + GPU 3`）上测量 `delta_us = total_us(combine + comm) - baseline_us(moe_combine)`。
   - 对比 PCIe Gen5 单向物理上限 `55.6 GB/s` 计算 `BusBW`，并校验双卡输出**逐位完全一致（bit-exact）**。
4. **冷启动与推理入图耗时（Cold-Start Capture Latency）**：
   - 从全新进程启动到完成多档位 bucket 预热与 CUDA Graph 捕获的端到端墙钟时间，直接量化**零 JIT 离线 AOT** 相对运行时编译的部署收益。
5. **5 项反作弊硬约束**：
   - **子进程隔离与来源核验（`--fso-path`）**：每个测试单元在全新子进程运行，强制校验 `fish_scales_ops.__file__` 路径归属。
   - **交替轮次取中位数**：每组 3 轮交替运行 `30–200` 次 CUDA Graph replay，取中位数消除系统抖动。
   - **计时后全槽位原地 OOD 篡改 Replay（`--verify-replay`）**：计时结束后原地覆写**全部轮换槽位（`0..R-1`）**的输入（含 MoE `topk_ids`/`topk_w`），重放同一张已捕获 CUDA Graph，断言输出真实改变且与全新 eager 计算严格对齐（`rel_l2 <= 1e-3`, `cos >= 0.99999`）。
   - **反量化纯 FP64 精确校验**：正确性测试采用反量化纯 FP64 精确参考叠加逐行 `max_row_rel_l2` 约束，杜绝坏行隐藏在全局余弦相似度中。

---

## 3. 全平台实测结果汇总（`0.3.0` vs `V2`）

### 3.1 NVIDIA GeForce RTX 5090（`sm_120a`）— Issue `#6`、`#12` 与硬化性能套件

#### Issue #6A：双卡 RTX 5090（PHB）PCIe Gen5 P2P `fso.comm` vs `0.3.0` NCCL（`Qwen3.5-35B-A3B` EP=2，`H=2048`）

| Batch `M` | `0.3.0`（`combine + NCCL`）净增 | `V2` 融合 `combine + P2P` 净增 | Issue #6 目标 | 相对 `0.3.0` NCCL 加速比 | 说明 |
|---:|---:|---:|---:|---:|---|
| `M=1` | `+5.97 µs`（总 `6.74 µs`） | **`+1.79 µs`**（总 `2.56 µs`） | `≤ 8 µs` | **`3.33×`** | 双卡逐位一致，零原子操作 |
| `M=2` | `+5.92 µs`（总 `6.74 µs`） | **`+1.85 µs`**（总 `2.67 µs`） | `≤ 8 µs` | **`3.20×`** | 非融合 P2P：`+2.05 µs`（`2.89×`） |
| `M=8` | `+7.38 µs`（总 `8.20 µs`） | **`+2.25 µs`**（总 `3.07 µs`） | `≤ 8 µs` | **`3.28×`** | 非融合 P2P：`+2.46 µs`（`3.00×`） |
| `M=16` | `+7.69 µs`（总 `8.51 µs`） | **`+2.77 µs`**（总 `3.60 µs`） | `≤ 12 µs` | **`2.77×`** | 非融合 P2P：`+3.07 µs`（`2.50×`） |
| `M=32` | `+10.64 µs`（总 `11.51 µs`） | **`+4.04 µs`**（总 `4.92 µs`） | `≤ 12 µs` | **`2.63×`** | 非融合 P2P：`+4.35 µs`（`2.45×`） |
| `M=64` | `+15.93 µs`（总 `16.96 µs`） | **`+6.50 µs`**（总 `7.48 µs`） | `≤ 16 µs` | **`2.45×`** | 峰值 BusBW **`50.1 GB/s`**（PCIe Gen5 上限 `90.2%`） |

#### Issue #6B、Issue #12C、Attention 与量化（RTX 5090 `sm_120a`）

| 负载 / 套件 | `0.3.0` | `V2 (fish-scales-ops)` | 加速比（`×`） | 效率与关键说明 |
|---|---:|---:|---:|---|
| **Issue #6B：Qwen3.5-35B-A3B EP=2（`E_local=128`）** `M=1` | `13.91 µs` | **`12.86 µs`** | **`1.08×`** | `979 GB/s`（EP=2 10/10 全胜 `1.06×–1.11×`） |
| **Issue #6B：EP=2** `M=32` / `M=64` | `160.60 µs` / `223.50 µs` | **`144.91 µs`** / **`204.45 µs`** | **`1.11×`** / **`1.09×`** | **`1,693 GB/s`**（GDDR7 标称 `94.5%`） |
| **Issue #6B：EP=2** `M=8192` | `308.2 TF` | **`326.7 TF`** | **`1.06×`** | `39.0%` MFU |
| **Issue #12C：`qkv_tp2 [2560×2048]`** `M=1`（`bf16 x`） | `3.92 µs` | **`3.50 µs`** | **`1.12×`** | 相对 cuBLAS `-59.4%` |
| **Issue #12C：`qkv_tp2 [2560×2048]`** `M=32`（`bf16 x` / `2b`） | `7.43 µs` / `5.49 µs` | **`6.16 µs`** / **`5.12 µs`** | **`1.21×`** / **`1.07×`** | 单发射 `32×64`（相对 cuBLAS `-49.0%` / `-57.7%`） |
| **Issue #12C：`o_tp2 [2048×2048]`** `M=32`（`bf16 x` / `2b`） | `7.50 µs` / `4.74 µs` | **`6.18 µs`** / **`4.53 µs`** | **`1.21×`** / **`1.05×`** | 彻底解决 Issue #12 已知短板行 |
| **Issue #12C：48 层 TP2 Decode** `M=1`（`bf16 x`） | `332.5 µs` | **`308.4 µs`** | **`1.08×`** | 相对 cuBLAS（`768.7 µs`）`-59.9%` |
| **Issue #12C：48 层 TP2 Decode** `M=32`（`bf16 x` / `prod` / `2b`） | `716.8 / 623.4 / 490.7 µs` | **`592.6 / 542.6 / 463.2 µs`** | **`1.21× / 1.15× / 1.06×`** | 相对 cuBLAS（`965.0 µs`）`-38.6% / -43.8% / -52.0%` |
| **Dense Perf**：`decode_bf16x_16x2560x4096` / `prefill 4096³` | `10.9 µs` / `225.1 µs` | **`9.94 µs`** / **`212.6 µs`** | **`1.10×`** / **`1.06×`** | `1,109 GB/s` / **`646.5 TF`（`77.1%` MFU）** |
| **MXFP8 Attention**：`decode B=1 KV=4096 D=256` | `47.1 µs` | **`16.82 µs`** | **`2.80×`** | `decode B=16 D=256`：**`1,589 GB/s`（标称 `88.7%`）** |
| **MXFP8 Attention**：`paged_prefill D=128` / `prefill D=256` | `204.2 TF` / `278.9 TF` | **`371.7 TF`** / **`384.9 TF`** | **`1.82×`** / **`1.38×`** | 0 `0x7F` 尾部 NaN，展开式 Softmax |
| **量化**：`q128x128 [16384×4096]` | `820.9 µs`（`245 GB/s`） | **`177.5 µs`**（`1,135 GB/s`） | **`4.63×`** | 拷贝基线 MBU `74.9%` |

---

### 3.2 NVIDIA B300 SXM6 AC（`sm_103`）— Issue `#12`、`#13` 与硬化性能套件

#### Issue #13：34 负载全量 MoE 评测（`fso.moe.layer`）

| 子套件 | 相对 `0.3.0` 胜率 | 代表性实测对比（`0.3.0` → `V2`） | 峰值硬件效率 |
|---|---:|---|---|
| **Table 13A：Family B Uniform**（`E=128, H=2048, I=768`, `M=1..8192`） | **10 / 13 胜**（`1.02×–1.09×`） | `M=64`: `101.40 →` **`97.78 µs`**（`1.04×`）；`M=1280`（ptr-array）: `157.32 →` **`144.57 µs`**（**`1.09×`**）；`M=2048`: `188.02 →` **`176.49 µs`**（**`1.07×`**） | **`6,032 GB/s`**（拷贝基线 `95.3%`），**`876.1 TF`**（`M=2048`） |
| **Table 13B：偏斜 Zipf**（`s=0.451` & `s=1.2`） | **6 / 7 胜**（`1.02×–1.10×`） | `zipf:1.2 M=1024`: `150.72 →` **`136.96 µs`**（**`1.10×`**）；`zipf:0.451 M=2048`: `184.57 →` **`170.32 µs`**（**`1.08×`**） | **`907.8 TF`**（`zipf:0.451 M=2048`），**`5,999 GB/s`**（`M=64`） |
| **Table 13C：Padded Buckets**（`8\|1` .. `512\|128`） | 大桶 padding 开销显著更低 | `512\|1`: `21.89 µs (+35.0% pad) →` **`21.54 µs (+22.7% pad)`**（`1.02×`）；`512\|128`: `109.10 →` **`106.78 µs`**（`1.02×`）；`64\|16`: **`68.35 µs`**（`1.02×`） | Compact 路由直接跳过 `-1` 填充行 |
| **Table 13D：`B_ep2`（`E_local=64`）与 Family C（`E=256`）** | **3 / 4 胜**（`1.02×–1.25×`） | `B_ep2 M=1024`: `95.99 →` **`77.07 µs`**（**`1.25×`**，`502.8 TF`）；Fam C `M=256`: **`136.89 µs`**（`1.02×`）；Fam C `M=2048`: **`183.97 µs`**（**`1.07×`**） | **`5,883 GB/s`**（Fam C `M=256`） |

#### Issue #12A & #12B：B300 完整 195 层音频塔、48 层 LLM Decode、量化与冷启动

| 负载 | `0.3.0` | `V2 (fish-scales-ops)` | 加速比（`×`） | 关键说明 |
|---|---:|---:|---:|---|
| **Table 12A：195 层音频塔** `M=1079` 推荐组合（`229k`） | `1,553.8 µs`（`-20.1%` vs bf16） | **`1,521.2 µs`**（`-21.7%` vs bf16） | **`1.02×`** | 双缓冲 `cp.async` 零冲突 `sRes` 端到端省 `-71.2 µs` |
| **Table 12A：195 层音频塔** `M=1079` `producer_ln`（`164k`） | `1,401.5 µs` | **`1,419.2 µs`**（`-27.0%` vs bf16） | `0.99×` | 较未缓冲 `ldg128` 再省 `-72.6 µs` |
| **Table 12A：195 层音频塔** `M=533` `direct_bf16` / `combo` | `1,530.8 / 1,162.6 µs` | **`1,507.6 / 1,171.4 µs`** | **`1.02×`** / `0.99×` | `direct_bf16` 在 `5/6` 个 `M` 档位反超（`1.01×–1.02×`） |
| **Table 12A：195 层音频塔** `M=78 / 117` `old_chain`（`681k`） | `1,787.7 / 1,795.0 µs` | **`1,697.3 / 1,700.1 µs`** | **`1.05× / 1.06×`** | 独立量化 + GEMM 链路更快 |
| **Table 12B：48 层 LLM Decode（`bf16 x`）** `M=1 / 16 / 48 / 64` | `513.5 / 546.9 / 610.7 / 615.6 µs` | **`506.3 / 531.4 / 582.2 / 594.6 µs`** | **`1.01×–1.05×`** | `o M=48`：**`6.16 µs`（`1.06×`）**；`qkv M=64`：**`5.99 µs`（`1.05×`）** |
| **Table 12B：`qkv M=2048` / `o M=48, 64, 8192`（`2b`）** | `21.19 / 5.01 / 5.01 / 54.12 µs` | **`20.60 / 4.86 / 4.87 / 53.50 µs`** | **`1.01×–1.03×`** | `o M=2048`（`2b`）由 `20.39` 降至 **`15.85 µs`**（`+28.6%`） |
| **量化**：`q128x128 [16384×4096]` | `979.9 µs`（`205 GB/s`） | **`107.7 µs`**（`1,869 GB/s`） | **`9.10×`** | 纯 CuTe-DSL 向量化内核 |
| **冷启动**：首次 `fso.dense.linear` 调用 | `~30–40 s`（运行时 JIT） | **`617.5 ms`**（仅 `dlopen`） | **`~50–65×`** | 彻底消除运行时 NVRTC / CUTLASS 编译 |

---

### 3.3 NVIDIA H200 SXM5（`sm_90a`）— Stage H4 完整验收

完整报告见 [docs/h4_sm90_report.md](../docs/h4_sm90_report.md) 与 [docs/hack-audit-sm90.md](../docs/hack-audit-sm90.md)：

| 算子域 | 相对 `0.3.0` 胜率与汇总 | 代表性实测数据 |
|---|---|---|
| **MoE 端到端（全部 9 套官方套件，139 cells）** | **129 / 139 胜（`92.8%`）**，**几何均值 `-3.27%`**，**9/9 套件全胜** | `fso_30a3 M=64`：**`3,978.5 GB/s`（拷贝基线 `96.0%`）**；`M=8192`：**`662.4 TF`**（`-11.4%`） |
| **Dense（`dense_A` / `dense_B` / `dense_C`）** | `63/95`、`24/34`、`71/102` 胜（中位 `-1.94%`..`-3.51%`） | `cubic_4096`：**`1,397 TFLOPS`（`70.6%` MFU）**；`dense_A`：**`3.17 TB/s`**（`76.4%` CF-MBU） |
| **Quant & MoE 胶水（60 个微形状）** | 几何均值 **`1.04×`** | `moe_topk` **`1.224×–1.613×`**，`silu_chunk_mul_quantize_1x128_sorted` **`1.036×–1.212×`** |
| **冷启动入图（12 档 Serving Bucket）** | **零运行时 JIT** | Dense 12 档入图：**`0.75 s`** vs `26.61 s`（**`35.5×`**）；MoE 12 档：**`0.90 s`** vs `3.07 s`（**`3.41×`**） |

---

### 3.4 诚实归因：个别极小 `M` 仍为 `0.91×–0.96×` 的根因

秉持诚实评测原则，B300（`sm_103`）上仍有少量极低延迟单元处于 `0.91×–0.96×` 区间，其物理根因清晰透明：
- **B300 音频塔 `M=78..364` `producer_ln`（`0.92×–0.96×`）及 LLM `qkv`/`o` `M=1..32` `2b`（`0.90×–0.96×`）**：单层仅耗时 `3.7–4.8 µs`，剩余的 `~0.2–0.3 µs/层` 差异源自 TMA/Cluster Epilogue 固定启动常数（164 个图节点累积约 `35–50 µs`）。通过双缓冲 `cp.async` `sRes` 优化，我们已彻底消除原有的 `+3.3..+3.6 µs/层` 残差加载停顿，使 `M=1079` 推荐组合（`1.02×`）与 `M=533/1079` `direct_bf16`（`1.01×–1.02×`）成功反超；同时 `V2` 在冷启动（`50×`）、MoE（`1.02×–1.25×`）与 `q128×128`（`9.10×`）上取得大幅领先。
- **B300 `s8` Split-K 诚实裁剪**：冷 L2 A/B 实测表明 8-CTA DSMEM 簇（`cluster=(1,1,8)`）因 7 节点串行归约开销在所有 `M=1..64` 上均劣于 `s4`（如 `o M=1`：`7.07 µs` vs `4.23 µs`），故已全部诚实裁剪，不留任何被支配核。

---

## 4. 基准脚本说明与运行命令

### `bench/` 目录脚本清点

| 文件 | 适用平台 | 核心用途 |
|---|---|---|
| [run_perf_sm120.py](run_perf_sm120.py) | RTX 5090（`sm_120a`） | 5 大套件（`quant`、`dense`、`cubic`、`moe`、`attention`）冷 L2 MBU & 双时钟 MFU 基准框架，支持 `--fso-path` 隔离、`--verify-replay` 与实时 SM 频率采集 |
| [perf_report.py](perf_report.py) | 纯 CPU（零 PyTorch 依赖） | 生成 GitHub Markdown 汇总表与 `0.3.0` vs `V2` A/B 对比表，附分套件几何均值、`> 30 MHz` 频偏告警与 `--fail-regression` 门禁 |
| [bench_p2p_comm_5090.py](bench_p2p_comm_5090.py) | 双卡 RTX 5090（`PHB`，GPUs 2,3） | Issue #6 双进程 CUDA Graph 实测：`fso.comm` 融合/非融合 P2P vs NCCL（`M=1..64` 及 prefill），附逐位一致校验与 107 次通信整步收益核算 |
| [bench_qwen35_35a3_5090_tp2.py](bench_qwen35_35a3_5090_tp2.py) | 单卡 / 双卡 RTX 5090（`sm_120a`） | `Qwen3.5-35B-A3B`（40 层：10 层 Full-Attn + 30 层 Gated DeltaNet）TP=2 / EP=2 端到端冷 L2 业务基准与整步汇总 |
| [bench_moe_ep.py](bench_moe_ep.py) | RTX 5090 / B300 | 单层 MXFP4A8 MoE，比较双卡 FSO P2P、NCCL 和可选的 DeepEP，图重放时更新路由 |

<a id="moe-p2p-5090"></a>

### 双 RTX 5090 的实验性 MoE AllGather

`--methods fso-p2p` 只在同机两张不同的 NVIDIA GeForce RTX 5090（SM120）上启用，要求两端都能通过 PCIe 直接访问对方。该选项与 FSO 的默认调度和构建相互独立。显式选择时如设备条件不符，程序会报错。前向图只包括[自定义 AllGather](p2p_5090.cu)、`fso.moe.layer` 和 `fso.comm.reduce_scatter`。NCCL 用于图外初始化、同步、校验及对照组。

以下命令均无需安装 DeepEP。请从项目根目录运行。共享主机上请通过队列将 CPU 构建与两次 GPU 测试分开提交，双卡测试使用 5090 的 2、3 号卡。动态库只需单独编译一次，构建脚本需要支持 `sm_120a` 的 nvcc、可加载的 CUDA 运行库以及 `nm`。它会检查动态符号并用 Python 解析启动函数，然后发布 `bench/libp2p_5090.so`。FSO wheel 包含 [Python 接口](../python/fish_scales_ops/comm/ep2_5090.py)，动态库独立提供。GPU 环境需能导入这一版完整的 SM120 FSO AOT 包。

```bash
CUDA_VISIBLE_DEVICES="" bash bench/build_p2p_5090.sh

python -m torch.distributed.run --standalone --nproc-per-node=2 bench/p2p_5090.py \
  --negative-checks --m 1 127 128 129 257 1024 1025 4096 --replays 12 --cycles 2

FSO_COMM_MAX_SPIN=100000000 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  bench/bench_moe_ep.py --methods replica nccl packed fso-rs fso-p2p \
  --mode graph --routes uniform local --m 1 8 32 64 128 256 1024 4096 \
  --cold --slots 4 --samples 32 --phases --strict-shards --output runs/bench/p2p_5090.jsonl
```

**Python 接口。** 启动两个进程，都只看到相同顺序的两张卡。各进程调用 `torch.cuda.set_device(local_rank)`，初始化双 rank 默认进程组，再进入上下文。rank 0 负责 0–127 号专家，rank 1 负责 128–255 号专家。下面的权重和尺度均取自本卡的 128 个 MXFP4A8 专家，隐藏维度为 2048，中间维度为 512。进入上下文时才会加载动态库。导入模块和构造对象不会初始化 GPU。

```python
import fish_scales_ops as fso
from fish_scales_ops.comm.ep2_5090 import MoeEP2

experts = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
with MoeEP2(max_tokens=4096, library="bench/libp2p_5090.so") as ep:
    output = ep.layer(hidden, experts, topk_ids, topk_w)
```

如需分阶段执行，将上下文内部的调用替换为以下三行。

```python
    x, ids, weights = ep.dispatch(hidden, topk_ids, topk_w)
    partial = fso.moe.layer(x, experts, ids, weights)
    output = ep.combine(partial)
```

**输入约定。** 两端的每卡容量 `max_tokens`、调用顺序和每次行数 `1 ≤ M ≤ max_tokens` 均须相同。输入为三个连续、16 字节对齐的 CUDA 张量，分别是 BF16 激活 `[M,2048]`、int32 全局专家编号 `[M,8]` 和 FP32 概率 `[M,8]`。分发结果按 rank 0、rank 1 顺序组成 `2M` 行。编号减去本卡偏移，远端专家置为 `-1`，概率位模式原样保留。FSO 在 FC2 后加权一次。`combine` 将两份已加权的 BF16 `[2M,2048]` 局部结果相加，返回本卡输入对应的 BF16 `[M,2048]` 输出。

**流量。** `M` 始终是每卡的 token 数，两卡合计 `2M`。`local` 每个来源有 `t = round(M / 5)` 行需要远端专家，跨卡 token 占比为 `t/M`，跨卡专家分配占比为 `t/(2M)`。例如每卡 `M=64` 时，13/64 个 token（20.31%）和 52/512 次专家分配（10.16%）涉及远端。均匀路由命中远端的概率为 `1 − C(128,8)/C(256,8)`，约 99.65%。每卡每行 AllGather 发送 4160 字节，ReduceScatter 返回 4096 字节。不计同步标志，两种路由的每卡发送量均为 `8256 × M` 字节，每卡 `M=2048` 时为 16.125 MiB。即使多数专家在本地，链路流量仍随 M 线性增长。

**生命周期。** AllGather 和 ReduceScatter 各自使用一个 FSO CUDA IPC 工作区。两端在图捕获外共同进入和退出上下文。每个通信实例只在同一条流上顺序执行，各种形状先预热再捕获，所有重放都必须在退出前完成。退出后再销毁进程组。通信中途失败时需要重启两个进程。

**检查。** [独立测试](p2p_5090.py)逐次更换三个输入，保存连续重放结果，最后按字节核对，并重复建立和释放通信实例。`--negative-checks` 会先测试单侧缺库、捕获中初始化、错误维度、第二条流和后续正常收发。`--strict-shards` 在计时外将各分片方法的 BF16 输出与相同分片的三次 AllGather NCCL 参考逐位比较，覆盖全部轮换输入、换路由和计时后复验。任一 rank 有差异，两端均报错。用 `packed` 和 `fso-rs` 比较返回路径，用 `fso-rs` 和 `fso-p2p` 比较分发路径。

### 双卡 MoE 推理的对照方法

[bench_moe_ep.py](bench_moe_ep.py) 从 BF16 激活、int32 专家编号和 FP32 路由概率开始计时，直到源卡收到 BF16 输出。两张卡各提供不同的 `M` 个 token。每种方法都处理共 `2M` 个 token，按相同种子生成输入和 E2M1 打包权重。该层含 256 个专家，top-8 路由，隐藏维度 2048，SwiGLU 中间维度 512，使用原生 MXFP4A8。权重准备和 top-k 选择在计时前完成。

| 方法 | 计算和通信 |
|---|---|
| `single` | 单进程、单卡，将两份输入拼成 `2M`，使用完整的 256 个专家。 |
| `replica` | 两卡各保留完整的 256 个专家，各算本卡的 `M` 个 token。 |
| `nccl` | 三次 AllGather 分别收集激活、专家编号和概率。每卡将远端编号置为 `-1`，调用 128 个本地专家，再用 ReduceScatter 求和。 |
| `packed` | 按位打包成 int32，一次 AllGather 收齐三个张量。打包、还原连续存储、减去本卡专家编号偏移均计时。FSO 跳过越界编号，ReduceScatter 汇总加权结果。 |
| `fso-rs` | 与 `packed` 共用打包 AllGather 和本地 FSO 层，仅把返回路径换为 `fso.comm.reduce_scatter`。要求两张支持 P2P 的 SM120 卡。CUDA IPC 连接和数据自检在计时前完成。 |
| `fso-p2p` | 双 RTX 5090 专用的可选实验。CUDA IPC AllGather 分别生成激活、局部编号和原始概率，接 FSO MoE 与 ReduceScatter。见[构建和校验](#moe-p2p-5090)。 |
| `deepep` | DeepEP 2.6 每个 token 向每张命中卡发送一行。每卡按 GPU 接收计数屏蔽尾部未初始化行，运行本地 128 个专家，再用当轮 handle 做 combine。 |
| `deepep-sync` | DeepEP 在 CPU 等待精确接收行数，仅支持 `--mode eager`。 |

以下对照只需要 PyTorch、NCCL 和 FSO。各命令在项目根目录分别运行，使用共享主机时须通过共享 GPU 队列并保留队列提供的可见设备。请显式传入 `--methods`，省略时脚本默认选择 `nccl deepep`。

```bash
# 双卡对照，无需 DeepEP 或单独编译的 5090 动态库
python -m torch.distributed.run --standalone --nproc-per-node=2 bench/bench_moe_ep.py \
  --methods replica nccl packed --mode graph --routes uniform local \
  --m 1 8 32 64 128 256 1024 --cold --slots 4 --samples 32 \
  --phases --check-shards --output runs/bench/ep2.jsonl

# 单卡，种子、路由和每个来源的 token 数与双卡实验相同
python bench/bench_moe_ep.py --methods single --routes uniform local \
  --m 1 8 32 64 128 256 1024 --cold --slots 4 --samples 32 --output runs/bench/single.jsonl
```

如需测试 [DeepEP 2.6 官方版本](https://github.com/deepseek-ai/DeepEP/tree/091d508330867de3e77c00c2c1afda14bb6e1219)，请在支持该版本的环境下，将 `deepep` 加到双卡命令的 `--methods` 列表中。脚本会核对两卡属于同一 NVLink 域。

- **路由。** `uniform` 从 256 个专家中均匀选择 8 个不同专家。`local` 每卡有 `round(M / 5)` 个 token 选择本地、远端各 4 个专家，其余 token 仅选本地 8 个专家。故 `M=1` 的 local 全在本地。`traffic` 给出每个来源实际每轮平均计数与占比，一个 token 可同时命中两卡。
- **正确性。** 每轮重新计算分发方案，FSO 只在 FC2 后乘一次原始概率，DeepEP 做加法汇总。逐项核对分发后的源数据、编号和概率。恒等测试按命中的目标卡数返回一份或两份原激活，要求精确一致。计时前后在原地址更换激活与路由，检查重放输出。参考值是同一源输入在完整 FSO 层上的 BF16 输出，误差用 FP32 计算，全局相对 L2 限 1%，逐行相对 L2 限 2%，允许各分片的 BF16 舍入差异。该检查验证分片集成，两边使用相同的 FSO 计算。`--check-shards` 额外记录固定和更换输入后与三次 AllGather 的 NCCL 同分片输出的 BF16 位差异，仍按相同误差阈值判定是否通过。`--comm-only` 的总时间包含编号转换和恒等测试。
- **计时。** 完成初始化、JIT、预热和可选的图捕获后，用 CUDA event 计整轮前向。每个样本取两卡中较慢的平均耗时，再报预热后首样本、中位数、p90、p99，单位为微秒。常规模式每样本默认用固定输入重复 10 次，分位数反映每组均值，可用 `--iters` 调整。`--num-sms 0` 使用 DeepEP 官方估计值，也可为 dispatch 与 combine 主核指定偶数个 SM。上游复制和归约尾核仍可使用整卡 SM。
- **缓存。** `--cold` 每样本默认一次调用。每轮先读写容量为设备 L2 三倍的独立张量，复制轮换输入，再让当前流等待双卡单元素 NCCL AllReduce。这些动作均在计时区间外。JSONL 记录 `eviction_bytes` 和 `slots`。该方法施加缓存压力，无法保证具体的缓存未命中率。结果只反映单层延迟，不测 DRAM 带宽利用率，也不控制时钟频率。
- **结果。** `--output` 每完成一组便追加一行 JSONL。`timing.total` 包含路由格式转换、通信与计算。`--phases` 分别测 dispatch、本地计算和 combine，固定第一组路由，冷测时仍做缓存驱逐。仅独立测 combine 时复用固定 handle。各段独立测得的时间之和可能与完整前向不同。`torch_nccl_version` 对应 PyTorch 编译头文件，`nccl_runtime` 来自实际加载的动态库。

### 快速运行命令

```bash
# 1. 仅预览计划执行的 RTX 5090 基准单元（纯 CPU，不占卡）
python3 bench/run_perf_sm120.py --suites quant,dense,moe,attention,cubic --cold-dram --l2-hot --list

# 2. 分别跑 0.3.0 基线与 V2 候选（共享集群请务必包在 GPU 锁内执行）
python3 bench/run_perf_sm120.py --fso-path /path/to/fso-030/python \
  --suites quant,dense,moe,attention,cubic --cold-dram --verify-replay --out /tmp/sm120_030.jsonl
python3 bench/run_perf_sm120.py --fso-path ./python \
  --suites quant,dense,moe,attention,cubic --cold-dram --verify-replay --out /tmp/sm120_v2.jsonl

# 3. 生成 Markdown A/B 对比报表并启用 CI 回归门禁（纯 CPU）
python3 bench/perf_report.py diff /tmp/sm120_030.jsonl /tmp/sm120_v2.jsonl --markdown --fail-regression 0.98

# 4. 运行双卡 PCIe Gen5 P2P 通信对标基准（需在同 PHB 卡对上执行）
PYTHONPATH=python python3 bench/bench_p2p_comm_5090.py

# 5. 在 H200 / B300 / RTX 5090 上运行硬化 Pytest Roofline 性能套件
pytest -m perf -v -s --fso-030-path /path/to/fso-030/python
```

---

## 5. 工作负载矩阵与单单元 JSONL Schema（`run_perf_sm120.py`）

| 套件 | 覆盖形状 |
|---|---|
| `quant` | `q128x128`、`q1x128_packed`、`q1x32_packed`、`silu_chunk_mul_quantize_1x32`（`4096×4096`/`4096×8192` `l2_hot`；`16384×4096`/`16384×8192` 轮换 `>= 388 MiB` `cold_dram`） |
| `dense` | Decode 小 M（`bf16x` & `2b`）：`(1,2560,4096)`、`(1,6144,2560)`、`(4,2560,9728)`、`(16,2560,4096)`、`(1,19456,2560)`、`(32,2560,9728)`；Prefill（`mxfp8` & `linear_quantized`）：`(512,19456,2560)`、`(1024,4096,4096)`、`(2048,6144,2560)`、`(4096,4096,4096)` |
| `cubic` | 峰值 MFU 方阵扫描 `M=N=K in {1024, 2048, 4096, 6144, 8192}`（`mxfp8` & `bsfp8`） |
| `moe` | Family B（`Qwen3-30B-A3B`: `E=128, topk=8, H=2048, I=768`）`M in {1, 8, 64, 512, 4096}`；Family C（`Qwen3.5-35B-A3B`: `E=256, topk=8, H=2048, I=512`）`M in {1, 16, 64, 512, 2048}` |
| `attention` | Contiguous prefill `B=4, S=2048, Hq=32, Hkv=8, D in {64,128,256}`；Paged prefill `Q=512, KV=2048, D=128, ps=64`；Paged decode `B=16, KV=4096, ps=64, D in {128,256}` |

每份 JSONL 以 `{"kind": "meta", ...}` 来源元信息开头，随后每行记录一个单元的完整审计字段：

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
