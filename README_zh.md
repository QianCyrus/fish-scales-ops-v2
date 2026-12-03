# fish-scales-ops (V2)

[English](README.md) | [简体中文](README_zh.md)

基于 **纯 CuTe-DSL + 离线纯 CPU AOT + TVM-FFI + 纯 Python `torch.library`** 架构构建的新一代 GPU 算子库（`V2` 分支），完整覆盖 NVIDIA Hopper（**H200 `sm_90a`**）与 NVIDIA Blackwell（**B200 / B300 `sm_100f` / `sm_103a`**、**RTX 5090 `sm_120a`**）。

**fish-scales-ops V2** 实现了 **100% `0.3.0` 公共 API 与契约对齐**（59 个 `torch.ops` schema、85 个函数签名、`torch.compile(fullgraph=True)`、以及首次调用即可安全进入 CUDA Graph capture），同时彻底移除了 C++ CUDA 扩展编译与运行时 NVRTC/JIT，`import fish_scales_ops` 时**零 `cutlass` / `tvm_ffi` 导入**。

---

## 核心特性

- **纯 CuTe-DSL 离线 AOT，零运行时 JIT**：全部 **287** 个 GPU 内核均以纯 Python **CuTe-DSL** 编写，在纯 CPU 环境（`CUDA_VISIBLE_DEVICES=""`）下通过隔离 `spawn` 进程并行编译，经 **TVM-FFI** 链接为分架构动态库（`libfso_kernels_sm90a.so`、`libfso_kernels_sm100.so`、`libfso_kernels_sm120a.so`），彻底告别运行时 C++ 编译与首次调用几十秒的 JIT 卡顿。
- **纯净秒级导入 & 首次 CUDA Graph 安全**：`import fish_scales_ops` 不触发任何 `cutlass` / `tvm_ffi` 导入且零 `DeprecationWarning`；首次算子调用时按设备架构惰性 `dlopen` + `tvm_ffi.load_module`（`ArchDispatcher`），无需 eager 预热即可直接进行 CUDA Graph capture。
- **模块化 `_ops` 分发 & 参数化混合路由**：分架构后端清晰组织在 `_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py` 下，tile 切换阈值、Split-K/Stream-K 策略、PDL 开关与 batch-invariance 规则全部外置到经 schema 校验的 JSON 配置表（`tuned/{sm90a,sm100,sm120a}.json`），杜绝黑盒 C++ 硬编码。
- **6 道自动化门禁 & 独立 KDA 对抗式审计**：所有编译产物均直接从 `.o` 内嵌 CUDA ELF 做 `cuobjdump` 审计（硬性要求 `STACK=0, LOCAL=0, REG<=cap`、全集 cubin SHA256 唯一及 `sm_90a` SASS stage-release 核验），并参照 [NVlabs/kda](https://github.com/NVlabs/kda) 经独立审计员通过纯 FP64 参考、OOD/极值输入与计时后原地篡改 CUDA Graph replay 全量验证。

---

## 系统架构

![fish-scales-ops 架构图](docs/architecture.png)

```mermaid
flowchart TB
    subgraph L1["1. 公共 Python 接口与 0.3.0 契约层 (python/fish_scales_ops/)"]
        API["fso.dense | fso.moe | fso.attention | fso.compat | fso.comm (惰性加载)"]
    end

    subgraph L2["2. 模块化 torch.library 注册与参数化混合路由"]
        REG["_ops/register.py (59 op schemas, 85 签名, FakeTensor / fullgraph compile)"]
        OPS["_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py"]
        CORE["_core/{buffers,config,device_ctx,fast_divmod,loader,routing,workspace}.py"]
        TUNED["tuned/{sm90a,sm100,sm120a}.json (离线调优策略表)"]
    end

    subgraph L3["3. 多架构惰性 TVM-FFI 加载层 (零运行时 JIT)"]
        LOADER["_core/loader.py (dlopen libcute_dsl_runtime.so RTLD_GLOBAL + tvm_ffi.load_module)"]
        SO90["_lib/libfso_kernels_sm90a.so (117 个 AOT 内核)"]
        SO100["_lib/libfso_kernels_sm100.so (92 个 AOT 内核)"]
        SO120["_lib/libfso_kernels_sm120a.so (78 个 AOT 内核)"]
    end

    subgraph L4["4. 纯 CuTe-DSL 内核库与离线纯 CPU AOT 构建链 (共 287 个)"]
        COMMON["kernels/common/ (quant_math, epilogue, mma_sm120, sync)"]
        K90["kernels/sm90/ — H200 sm_90a (117 个内核, 严格隔离)"]
        K100["kernels/sm100/ — B200/B300 sm_100f/sm_103a (92 个内核)"]
        K120["kernels/sm120/ — RTX 5090 sm_120a (78 个内核)"]
        BUILD["build/aot_build.py + build/gates.py (6 道自动化门禁)"]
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

### 支持架构与 AOT 内核清点

| 目标 GPU | 编译目标 | 动态库 | AOT 内核数 | 覆盖算子族 | 关键架构特性 |
|---|---|---|---:|---|---|
| **H200**（`sm_90`） | `sm_90a` | `libfso_kernels_sm90a.so` | **117** | Quant (8)、MoE Glue (11)、Dense (78)、MoE Grouped WGMMA (20) | 严格隔离 `kernels/sm90/`（零 NVRTC/JIT）、`TWO_SETS` TMA+WGMMA、Swap-AB + 簇内 DSMEM Split-K、5 族 MoE WGMMA（`Cluster 2×1×1` Split-Gate/Up、2-WG SwiGLU、3D TMA masked）、`FSO_BATCH_INVARIANT=1` |
| **B200 / B300**（`sm_100` / `sm_103`） | `sm_100f` / `sm_103a` | `libfso_kernels_sm100.so` | **92** | Quant (14)、Dense (59)、MoE (19) | `tcgen05` UMMA + TMEM Dense Peak / 融合 Quant-Out / Swap-AB Split-K & Persistent、7-Warp 独立调度 Fused FC1+FC2 MoE + `sEpi` `STG.128`、8-CTA DSMEM 聚类路由、零 SMEM Combine、`128×{128,192,256}` MoE Prefill |
| **RTX 5090**（`sm_120`） | `sm_120a` | `libfso_kernels_sm120a.so` | **78** | Quant (10)、Dense (20)、MoE (31)、Attention (12)、P2P Comm (5) | 全速 `QMMA.SF` MXFP8、Persistent Hybrid Stream-K Dense、WS 3D-TMA MoE + 8-CTA 聚类路由、`D=256` Fat-CTA / Split-KV Attention、PCIe Gen5 P2P `all_reduce` / `reduce_scatter` / `moe_combine_reduce` |
| **合计** | — | 3 份 `.so` 动态库 | **287** | 全部 5 大算子族 | 100% 纯 CuTe-DSL 离线纯 CPU AOT，287 个 cubin 全部 `STACK=0, LOCAL=0` |

---

## 实测性能亮点（诚实冷 L2 MBU & 双时钟 MFU）

所有访存型基准均强制采用 **冷 L2 缓冲区轮换**（H200 60 MiB L2 → 轮换池 `>= 120 MiB`；RTX 5090 96 MiB L2 → 轮换池 `>= 192 MiB`；B300 126 MiB L2 → 轮换池 `> 384–411 MiB`），在 CUDA Graph 内记录实时 SM 频率并做计时后 replay 正确性复验。

### NVIDIA H200 SXM5（`sm_90a`，132 SMs，4.80 TB/s HBM3e，1,979 TFLOP/s FP8 @ 1980 MHz）
同机实测冷拷贝基线（Cold-Copy Floor）：`4.145 TB/s`（标称 4.80 TB/s 的 `86.4%`）。Stage H4 完整验收（`31/31` 冻结契约运行、`74/74` 架构矩阵精确对齐）与 KDA 审计见 [docs/h4_sm90_report.md](docs/h4_sm90_report.md) 与 [docs/hack-audit-sm90.md](docs/hack-audit-sm90.md)：

| 基准套件 / 算子域 | 相对 `0.3.0` 对比 | 代表性实测数据 |
|---|---|---|
| **MoE 端到端（全部 9 套官方套件，139 cells）** | **129 / 139 胜（`92.8%`）**，**几何均值 `-3.27%` / 中位数 `-2.18%`**（9/9 套件全胜） | `fso_30a3 M=64`：**`3,978.5 GB/s`（96.0% 拷贝基线 MBU，`148.25–149.34 µs`）**；`fso_30a3 M=8192`：**`662.4 TFLOPS`（`33.5%` MFU，`-11.4%`）**；`fso_35a3 M=8192`：**`542.3 TFLOPS`（`-11.6%`）** |
| **Dense（`dense_A` / `dense_B` / `dense_C` / `mlp_fwd` + Issue #12）** | `dense_A`: **63/95 胜（中位 `-1.94%`）**；`dense_B`: **24/34（`-3.51%`）**；`dense_C`: **71/102（`-3.45%`）** | `dense_A`：**`1,337 TFLOPS`（67.6% MFU）**、**`3.17 TB/s`（76.4% CF-MBU）**；`dense_C`：**`1,279 TFLOPS`**、**`3.12 TB/s`**；独立 `cubic_4096`：**`1,397 TFLOPS`（70.6% MFU）** |
| **Quant & MoE 胶水（60 个微形状）** | 相对 `0.3.0` 快 **1.04×** | 峰值达 **92%+ 拷贝基线 MBU**（`moe_topk` `1.224×–1.613×`，`silu_chunk_mul_quantize_1x128_sorted` `1.036×–1.212×`） |
| **冷启动与推理 CUDA Graph 捕获** | **零运行时 JIT** | 12 档 Dense 预热 + 入图：**`0.75 s`** vs `0.3.0` **`26.61 s`（快 `35.5×`）**；12 档 MoE：**`0.90 s`** vs **`3.07 s`（快 `3.41×`）**；单形状 MoE 首次调用最高快 **`2.74×`** |

### NVIDIA GeForce RTX 5090（`sm_120a`，170 SMs，1,792 GB/s GDDR7，838 TF MXFP8 @ 2407 MHz）
同会话实测冷拷贝基线（Cold-Copy Floor）：`1,515.1 GB/s`。相对 `0.3.0` 达成 **130 / 130 全胜**（最低 `1.03×`，详见 [docs/hack-audit.md](docs/hack-audit.md) 与 [bench/README.md](bench/README.md)）：

| 基准套件 | 相对 `0.3.0` 几何平均 | 胜率 | 峰值实测吞吐 / 利用率 |
|---|---:|---:|---|
| **MoE EP=2（Uniform / Zipf / Padded）** | **1.073× / 1.066× / 1.098×** | 34 / 34 | `M=128`：**`1,708 GB/s`（95.3% MBU）**；`M=8192`：**`353.3 TFLOPS`** |
| **Dense TP=2（Decode + Prefill）** | **1.190×** | 78 / 78 | `M=1`：**`1,697 GB/s`（94.7% MBU）**；热 `4096³`：**`750.3 TFLOPS`（89.5% 标称）** |
| **MXFP8 Attention Prefill（`D=256`）** | **1.783×** | 5 / 5 | `S=8192`：**`571.2 TFLOPS`** |
| **MXFP8 Paged Prefill（`D=256`）** | **2.384×** | 3 / 3 | `B=4, Q=512`：**`493.8 TFLOPS`**（`147.9 µs`） |
| **MXFP8 Paged Decode** | **3.887×** | 10 / 10 | `B=1, KV=8192`：**21.52×**；`B=64, KV=8192`：**`1,584 GB/s`（88.4% MBU）** |

### NVIDIA B300 SXM6 AC（`sm_103`，148 SMs，8.0 TB/s HBM3e，4,927.3 TF FP8 @ 2032 MHz）
同会话实测冷拷贝基线：`6.33 TB/s`（标称 8.0 TB/s 的 `79.1%`）。完整审计与日志见 [docs/hack-audit-sm100.md](docs/hack-audit-sm100.md)：

| 算子族 | 相对 `0.3.0` / `cuBLAS` 对比 | 代表性实测数据 |
|---|---|---|
| **MoE 端到端（`fso.moe.layer`，4-leg ABBA）** | **28 / 28 全胜 `0.3.0`（`1.007×–1.074×`）** | `C_tp1 M=64`：**`6.495 TB/s`（81.2% 标称）**；`C_tp1 M=2048`：**1.074×**；`C_tp1 M=4096`：**1.072×**（`784.4 TF`）；`B_tp1 M=4096`：**`1,137.3 TFLOPS`** |
| **Dense Decode 冷 L2（`>406 MiB` 权重环）** | **22/24 胜/平 `0.3.0`（`1.00×–1.21×`）**，**24/24 胜 `cuBLAS`（`1.18×–2.42×`）** | `llm_gate_up M=16`：**`6.20 µs`（`4.425 TB/s` = 70.0% 拷贝基线）**；`audio_conv_out M=16`：**`4.61 µs`（1.21× vs `0.3.0`，1.90× vs `cuBLAS`）** |
| **Dense Compute & 融合 Epilogue** | 对齐至 **1.071×** `0.3.0`；融合路径 **2.30×–2.40×** `cuBLAS` | `audio_fc1` bias+erf-GELU：**`34.17 µs`（2.40× vs `cuBLAS+pt`）**；`audio_fc1` 融合量化输出：**`39.90 µs`（1.071× vs `0.3.0`，2.30× vs `cuBLAS+qout`）**；`cubic_8192`：**`3,218.6 TFLOPS`（65.3% MFU）** |
| **量化（`128×128` / 分组 Gather）** | **5.59×**（`q128×128`），**1.48×–1.91×**（分组 Gather） | `q128×128 [4096×4096]`：`43.04 µs` vs `240.71 µs` |
| **冷启动延迟** | **零运行时 JIT** | 首次 `dense.linear (M=1)`：**`617.5 ms`**（仅一次 `dlopen`）vs `0.3.0` 命中磁盘缓存 `1,702 ms`（冷缓存 `cute.compile` ~30–40 s） |

---

## 快速开始

### 1. 环境依赖

- **运行时**：Python `>= 3.10`、CUDA `13.0+`、PyTorch `>= 2.11`、`apache-tvm-ffi >= 0.1.11`
- **仅构建期（AOT 编译）**：`nvidia-cutlass-dsl`（运行时完全不导入）+ CUDA Toolkit（Gate 6 需 `cuobjdump`）

### 2. 纯 CPU 离线 AOT 构建与门禁校验

编译阶段完全不需要占用 GPU：

```bash
# 编译 H200 (sm_90a — 117 个内核)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_90a --jobs 16

# 编译 B200 / B300 (sm_100f — 92 个内核)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_100f --jobs 16

# 编译 RTX 5090 (sm_120a — 78 个内核)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_120a --jobs 8

# 运行全部 6 道静态、契约、导入、AST 与 ELF 二进制门禁
CUDA_VISIBLE_DEVICES="" python3 build/gates.py
```

### 3. 安装与使用

```bash
# 完成目标架构 AOT 编译后可编辑安装
pip install --no-build-isolation -e python

# 或直接从源码树运行
PYTHONPATH=python python3 -c "import fish_scales_ops as fso; print(fso.build_info())"
```

### 4. Pytest 测试运行

项目通过 [pytest.ini](pytest.ini) 配置了 `cpu`、`sm90`、`sm100`、`sm120`、`multi_gpu`、`perf`、`ref_030` 标记：

```bash
# 仅运行纯 CPU 单元测试、契约与路由检查（无需 GPU）
pytest tests/cpu/

# 在目标 GPU 上运行全部正确性与精度对齐测试（默认排除性能基准）
pytest tests/ -m "not perf"

# 运行 Roofline / 冷 L2 性能基准
pytest -m perf
```

---

## 使用示例

### Dense MXFP8 / Block-FP8 线性层（`fso.dense`）

```python
import torch
import fish_scales_ops as fso

x = torch.randn(64, 2560, dtype=torch.bfloat16, device="cuda")
w = torch.randn(4096, 2560, dtype=torch.bfloat16, device="cuda")
bias = torch.randn(4096, dtype=torch.bfloat16, device="cuda")

dw = fso.dense.prepare_weight(w, format="mxfp8")  # sm_90 请使用 format="bsfp8"
y = fso.dense.linear(x, dw, bias=bias, activation="gelu_erf")

# 融合 GEMM + 激活 + MXFP8 输出量化（sm_100 / sm_120）
yq, sy = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")
```

### 分组 MoE 层（`fso.moe`）

```python
import torch
import fish_scales_ops as fso

M, E, H, I, topk = 64, 128, 2048, 768, 8
x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda")
w13 = torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device="cuda")
w2 = torch.randn(E, H, I, dtype=torch.bfloat16, device="cuda")
logits = torch.randn(M, E, dtype=torch.bfloat16, device="cuda")

experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")  # sm_90 请使用 format="bsfp8"
topk_ids, topk_w = fso.moe.router_topk(logits, topk=topk, renormalize=True)
out = fso.moe.layer(x, experts, topk_ids, topk_w)
```

### MXFP8 Flash Attention（`fso.attention`，`sm_120a`）

```python
import torch
import fish_scales_ops as fso

B, S, Hq, Hkv, D = 4, 2048, 32, 8, 128
q = torch.randn(B, S, Hq, D, dtype=torch.bfloat16, device="cuda")
k = torch.randn(B, S, Hkv, D, dtype=torch.bfloat16, device="cuda")
v = torch.randn(B, S, Hkv, D, dtype=torch.bfloat16, device="cuda")

out = fso.attention.mxfp8_fwd(q, k, v, causal=True)
```

### 双卡 PCIe Gen5 P2P 集合通信（`fso.comm`，`sm_120a`）

```python
import fish_scales_ops as fso

comm = fso.comm.prepare(world_size=2, rank=rank, max_tokens=4096, hidden=2048)
y = fso.comm.all_reduce(x, comm, residual=res, norm_weight=gamma)
```

---

## 测试、基准与安全审计

- **6 道构建门禁**：`CUDA_VISIBLE_DEVICES="" python3 build/gates.py` 依次核验：(1) `0.3.0` 算子 schema 与签名快照、(2) 冻结 `test_public_surface.py`、(3) 纯净导入（`-W error::DeprecationWarning`，零 `cutlass`/`tvm_ffi`）、(4) 调优表 schema 对齐、(5) 宿主路由 AST 静态检查、(6) `.o` 内嵌 ELF `cuobjdump -res-usage`（`STACK=0, LOCAL=0, REG<=cap`）、全集 cubin SHA256 唯一性及 `sm_90a` SASS stage-release 检查。
- **模块化 Pytest 与契约测试**：`tests/`（`tests/cpu/`、`tests/{quant,dense,moe,attention,comm}/`）提供分家族全量测试；`contracts/0.3.0/tests/` 保留完整冻结 `0.3.0` 契约测试集。
- **诚实基准工具链**：RTX 5090 冷 DRAM MBU 与双时钟 MFU 基准详见 [bench/README.md](bench/README.md)；B300 诚实冷 L2 基准位于 `runs/audit/probe_honest_mfu_mbu.py`。
- **独立 KDA 对抗式审计**：完整的 A–H 检查项、纯 FP64/OOD/CUDA Graph 原地篡改探针及闭环修复日志见 [docs/hack-audit-sm90.md](docs/hack-audit-sm90.md)（`sm_90a`）、[docs/hack-audit-sm100.md](docs/hack-audit-sm100.md)（`sm_100f`）与 [docs/hack-audit.md](docs/hack-audit.md)（`sm_120a`）。

---

## 目录结构

```text
.
├── build/                 # 离线纯 CPU AOT 构建器 (aot_build.py)、manifest (sm_90a/sm_100f/sm_120a)、6 道门禁 (gates.py)
├── kernels/
│   ├── common/            # 共享 CuTe-DSL 数学、epilogue、同步与 MMA 原语
│   ├── sm90/              # H200 (sm_90a) 117 个纯 CuTe-DSL 内核（严格隔离）
│   ├── sm100/             # B200/B300 (sm_100f / sm_103a) 92 个纯 CuTe-DSL 内核
│   └── sm120/             # RTX 5090 (sm_120a) 78 个纯 CuTe-DSL 内核
├── python/fish_scales_ops/
│   ├── _core/             # 统一缓冲区、ArchDispatcher、多架构惰性 TVM-FFI 加载器、混合路由、fast_divmod、workspace、config
│   ├── _ops/              # 纯 Python torch.library 注册与模块化 {quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py
│   ├── dense/ moe/ attention/ comm/ compat/ gemm/  # 公共 Python API
│   └── include/fso/       # C 激活契约头文件 (activation_contract.h)
├── tuned/                 # 离线调优路由策略表 (sm90a.json, sm100.json, sm120a.json)
├── spec/                  # 算子 schema、量化契约与调优表 schema 定义
├── contracts/0.3.0/       # 冻结 0.3.0 契约快照与全量回归测试集
├── tests/                 # Pytest 测试套件 (conftest.py, utils/, cpu/, quant/, dense/, moe/, attention/, comm/)
├── bench/                 # 诚实冷 L2 MBU 与双时钟 MFU 基准套件
├── runs/audit/            # 独立 KDA FP64/OOD/CUDA Graph 对抗式探针脚本
└── docs/                  # 架构图 (architecture.png)、H200 H0–H4 报告与 KDA 对抗式审计报告
```

---

## 开源协议

本项目基于 **Apache License 2.0** 协议发布（见 `python/pyproject.toml`）。`kernels/sm100/_vendor/flashinfer_sm100_blockscaled/` 下的 SM100 基础模板保留上游 Apache-2.0 `LICENSE` 与 `TRIM.diff`。
