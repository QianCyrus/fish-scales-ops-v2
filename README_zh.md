# fish-scales-ops (V2)

[English](README.md) | [简体中文](README_zh.md)

基于 **纯 CuTe-DSL + 离线纯 CPU AOT + TVM-FFI + 纯 Python `torch.library`** 架构构建的新一代 GPU 算子库（`V2` 分支），完整覆盖 NVIDIA Hopper（**H200 `sm_90a`**）与 NVIDIA Blackwell（**B200 / B300 `sm_100f` / `sm_103a`**、**RTX 5090 `sm_120a`**）。

**fish-scales-ops V2** 实现了 **100% `0.3.0` 公共 API 与契约对齐**（59 个 `torch.ops` schema、85 个函数签名、`torch.compile(fullgraph=True)`、以及首次调用即可安全进入 CUDA Graph capture），同时彻底移除了 C++ CUDA 扩展编译与运行时 NVRTC/JIT，通过 **Gate 7 静态可达性门禁** 保证全库 **269** 个交付内核**零死核、零冗余基线核**，且 `import fish_scales_ops` 时**零 `cutlass` / `tvm_ffi` 导入**。

---

## 核心特性

- **纯 CuTe-DSL 离线 AOT，零运行时 JIT**：全部 **269** 个帕累托最优 GPU 内核均以纯 Python **CuTe-DSL** 编写，在纯 CPU 环境（`CUDA_VISIBLE_DEVICES=""`）下通过隔离 `spawn` 进程并行编译，经 **TVM-FFI** 链接为分架构动态库（`libfso_kernels_sm90a.so`、`libfso_kernels_sm100.so`、`libfso_kernels_sm120a.so`），彻底告别运行时 C++ 编译与首次调用几十秒的 JIT 卡顿。
- **纯净秒级导入 & 首次 CUDA Graph 安全**：`import fish_scales_ops` 不触发任何 `cutlass` / `tvm_ffi` 导入且零 `DeprecationWarning`；首次算子调用时按设备架构惰性 `dlopen` + `tvm_ffi.load_module`（`ArchDispatcher`），无需 eager 预热即可直接进行 CUDA Graph capture（H200 冷启动入图提速 `35.5×`，B300 首次调用仅 `~0.62 s` vs `0.3.0` 的 `30–40 s` 冷 JIT）。
- **模块化 `_ops` 分发 & 参数化帕累托多区间路由**：分架构后端清晰组织在 `_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py` 下，tile 切换阈值、Split-K/Stream-K 策略、PDL 开关与 batch-invariance 规则全部外置到经 schema 校验的 JSON 配置表（`tuned/{sm90a,sm100,sm120a}.json`），杜绝黑盒 C++ 硬编码。
- **7 道自动化门禁 & 独立 KDA 对抗式审计**：所有编译产物均直接从 `.o` 内嵌 CUDA ELF 做 `cuobjdump` 审计（硬性要求 `STACK=0, LOCAL=0, REG<=cap`、全集 cubin SHA256 唯一、`sm_90a` SASS stage-release 核验，以及 **Gate 7 静态 Manifest 可达性检查，确保 0 死核**），并参照 [NVlabs/kda](https://github.com/NVlabs/kda) 经独立审计员通过纯 FP64 参考、OOD/极值输入与计时后原地篡改 CUDA Graph replay 全量验证。

---

## 项目架构深度解析

![fish-scales-ops 架构图](docs/architecture.png)

### 四层解耦架构

```mermaid
flowchart TB
    subgraph L1["第 1 层：公共 Python API 与冻结 0.3.0 契约层 (python/fish_scales_ops/)"]
        API["fso.dense | fso.moe | fso.attention | fso.compat | fso.comm (惰性加载) | fso.gemm (兼容别名)"]
    end

    subgraph L2["第 2 层：纯 Python torch.library 注册与参数化混合路由"]
        REG["_ops/register.py (59 op schemas, 85 签名, FakeTensor / torch.compile fullgraph=True)"]
        OPS["_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py"]
        CORE["_core/{buffers,config,device_ctx,fast_divmod,loader,routing,workspace}.py"]
        TUNED["tuned/{sm90a,sm100,sm120a}.json (经 Schema 校验的离线调优策略表)"]
    end

    subgraph L3["第 3 层：多架构惰性 TVM-FFI 运行时加载层 (零运行时 JIT)"]
        LOADER["_core/loader.py (dlopen libcute_dsl_runtime.so RTLD_GLOBAL + tvm_ffi.load_module)"]
        SO90["_lib/libfso_kernels_sm90a.so (117 个 AOT 内核)"]
        SO100["_lib/libfso_kernels_sm100.so (77 个 AOT 内核)"]
        SO120["_lib/libfso_kernels_sm120a.so (75 个 AOT 内核)"]
    end

    subgraph L4["第 4 层：纯 CuTe-DSL 内核库与离线纯 CPU AOT 构建链 (共 269 个)"]
        COMMON["kernels/common/ (quant_math, epilogue, mma_sm120, sync)"]
        K90["kernels/sm90/ — H200 sm_90a (117 个内核, 严格隔离)"]
        K100["kernels/sm100/ — B200/B300 sm_100f/sm_103a (77 个内核)"]
        K120["kernels/sm120/ — RTX 5090 sm_120a (75 个内核)"]
        BUILD["build/aot_build.py + build/gates.py (7 道自动化 CI 门禁)"]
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

### 运行时调用与惰性加载生命周期

1. **导入阶段（`import fish_scales_ops as fso`）**：
   - 纯 CPU 完成全部 59 个 `torch.library` schema 与 5 个 `FakeTensor` meta 核注册，不触发 CUDA 初始化，也不导入 `cutlass` 或 `tvm_ffi`。
   - `fso.comm` 通过模块级 `__getattr__` 惰性加载，非多卡 P2P 场景零额外开销。
2. **首次调用 / 直接进入 CUDA Graph 捕获（如 `fso.dense.linear(...)`、`fso.moe.layer(...)`）**：
   - `ArchDispatcher` 根据输入张量所在设备（`sm_90`、`sm_100`/`sm_103` 或 `sm_120`）解析按卡缓存的 `DeviceContext`（SM 数、L2 容量、调优 JSON 策略及图捕获安全的 scratch 缓冲池）。
   - `_core/loader.py` 首次调用时惰性 `dlopen` 随包发布的 `libcute_dsl_runtime.so`（`RTLD_GLOBAL`），并通过 `tvm_ffi.load_module` 一次加载对应架构的 `libfso_kernels_<arch>.so`（按架构全局缓存，全程零 NVRTC/JIT）。
   - `_core/buffers.py` 与 `_core/workspace.py` 复用预分配的设备工作区，确保首次 CUDA Graph capture 与后续 replay 期间不触发隐式 Host-Device 同步或指针失效。
3. **帕累托多区间路由设计（为什么保留多个最优内核，但 0 死核？）**：
   - 推理工作负载横跨截然不同的硬件瓶颈区间，单个通用内核往往会损失 2–4× 性能；因此每个架构仅保留**最小帕累托前沿集合**：
     - **Decode 小 Batch（`M <= 64`，访存受限）**：采用 Swap-AB + 簇内 DSMEM Split-K（`sm_90a`/`sm_100f`）或 Warp-Specialized Small-M / 单次发射 `32×64`（`sm_120a`）。
     - **中 `M` 单波满载区间**：1-SM / 2-SM 单波 tile（`128×64`、`128×128`、`256×128`、`256×256_st`），配合双缓冲 `cp.async` + 零 Bank 冲突 `sRes` 残差预取与融合量化输出（`linear_quantized`）。
     - **Prefill 大 `M`（算力受限）**：Persistent CLC / `TWO_SETS` TMA+WGMMA / Hybrid Stream-K，直逼双时钟峰值 MFU。
   - **零死核 / 零冗余基线核（Gate 7 强约束）**：所有被帕累托支配或仅用于历史基线的 cubin 均已彻底裁剪（如裁剪 20 个 SM100 冗余 Dense 变体与 3 个不可达 SM120 `mid32` MoE 变体），并由 **Gate 7（`gate_manifest_reachability`）** 在每次构建时静态校验 100% 路由可达性。
4. **构建期与运行期彻底解耦**：
   - `nvidia-cutlass-dsl`（`cutlass.cute`）仅在离线纯 CPU 构建期（`CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py`）使用。
   - 每个内核在完全隔离的 `spawn` 子进程中编译（`max_tasks_per_child=1`、独立 dump/cache 目录、基于源码与 manifest 的 SHA256 内容哈希缓存），杜绝跨核缓存污染。

### 支持架构与帕累托最优 AOT 内核清点

| 目标 GPU | 编译目标 | 动态库 | AOT 内核数 | 覆盖算子族 | 关键架构特性 |
|---|---|---|---:|---|---|
| **H200**（`sm_90`） | `sm_90a` | `libfso_kernels_sm90a.so` | **117** | Quant (8)、MoE Glue (11)、Dense (78)、MoE Grouped WGMMA (20) | 严格隔离 `kernels/sm90/`（零 NVRTC/JIT）、`TWO_SETS` TMA+WGMMA、Swap-AB + 簇内 DSMEM Split-K、5 族 MoE WGMMA（`Cluster 2×1×1` Split-Gate/Up、2-WG SwiGLU、3D TMA masked）、`FSO_BATCH_INVARIANT=1` |
| **B200 / B300**（`sm_100` / `sm_103`） | `sm_100f` / `sm_103a` | `libfso_kernels_sm100.so` | **77** | Quant (14)、Dense (44)、MoE (19) | `tcgen05` UMMA + TMEM 1-wave & CLC Dense Peak（`128x64`/`128x128`/`256x128_st`/`256x256_st`）、双缓冲 `cp.async` + 零 Bank 冲突 Swizzle `sRes` 残差 epilogue、无冲突 1-WG 融合 Quant-Out、Swap-AB Split-K（`s2`/`s4`）& Persistent、7-Warp 独立调度 Fused FC1+FC2 MoE（224 线程 `mSched` 重置）、8-CTA DSMEM 聚类路由、零 SMEM Combine、`128×{128,192,256}` MoE Prefill |
| **RTX 5090**（`sm_120`） | `sm_120a` | `libfso_kernels_sm120a.so` | **75** | Quant (10)、Dense (20)、MoE (28)、Attention (12)、P2P Comm (5) | 全速 `QMMA.SF` MXFP8、单发射 `32×64` 小 M + Persistent Hybrid Stream-K Dense、WS 3D-TMA MoE + 8-CTA 聚类路由、`D=32..256` 展开式 Softmax + 尾部 V 清理 Attention（`D=256` Fat-CTA / Split-KV）、PCIe Gen5 P2P `all_reduce` / `reduce_scatter` / `moe_combine_reduce` |
| **合计** | — | 3 份 `.so` 动态库 | **269** | 全部 5 大算子族 | 100% 纯 CuTe-DSL 离线纯 CPU AOT，269 个 cubin 全部 `STACK=0, LOCAL=0`，**0 不可达死核**（7/7 门禁全通过） |

---

## 实测性能亮点（诚实冷 L2 MBU & 双时钟 MFU）

所有访存型基准均强制采用 **冷 L2 缓冲区轮换**（H200 60 MiB L2 → 轮换池 `>= 120 MiB`；RTX 5090 96 MiB L2 → 轮换池 `>= 192 MiB`；B300 126 MiB L2 → 轮换池 `> 384–411 MiB`），在 CUDA Graph 内记录实时 SM 频率并做计时后原地篡改 replay 正确性复验。

### NVIDIA H200 SXM5（`sm_90a`，132 SMs，4.80 TB/s HBM3e，1,979 TFLOP/s FP8 @ 1980 MHz）
同机实测冷拷贝基线（Cold-Copy Floor）：`4.145 TB/s`（标称 4.80 TB/s 的 `86.4%`）。Stage H4 完整验收（`31/31` 冻结契约运行、`74/74` 架构矩阵精确对齐）与 KDA 审计见 [docs/h4_sm90_report.md](docs/h4_sm90_report.md) 与 [docs/hack-audit-sm90.md](docs/hack-audit-sm90.md)：

| 基准套件 / 算子域 | 相对 `0.3.0` 对比 | 代表性实测数据 |
|---|---|---|
| **MoE 端到端（全部 9 套官方套件，139 cells）** | **129 / 139 胜（`92.8%`）**，**几何均值 `-3.27%` / 中位数 `-2.18%`**（9/9 套件全胜） | `fso_30a3 M=64`：**`3,978.5 GB/s`（96.0% 拷贝基线 MBU，`148.25–149.34 µs`）**；`fso_30a3 M=8192`：**`662.4 TFLOPS`（`33.5%` MFU，`-11.4%`）**；`fso_35a3 M=8192`：**`542.3 TFLOPS`（`-11.6%`）** |
| **Dense（`dense_A` / `dense_B` / `dense_C` / `mlp_fwd` + Issue #12）** | `dense_A`: **63/95 胜（中位 `-1.94%`）**；`dense_B`: **24/34（`-3.51%`）**；`dense_C`: **71/102（`-3.45%`）** | `dense_A`：**`1,337 TFLOPS`（67.6% MFU）**、**`3.17 TB/s`（76.4% CF-MBU）**；`dense_C`：**`1,279 TFLOPS`**、**`3.12 TB/s`**；独立 `cubic_4096`：**`1,397 TFLOPS`（70.6% MFU）** |
| **Quant & MoE 胶水（60 个微形状）** | 相对 `0.3.0` 快 **1.04×** | 峰值达 **92%+ 拷贝基线 MBU**（`moe_topk` `1.224×–1.613×`，`silu_chunk_mul_quantize_1x128_sorted` `1.036×–1.212×`） |
| **冷启动与推理 CUDA Graph 捕获** | **零运行时 JIT** | 12 档 Dense 预热 + 入图：**`0.75 s`** vs `0.3.0` **`26.61 s`（快 `35.5×`）**；12 档 MoE：**`0.90 s`** vs **`3.07 s`（快 `3.41×`）**；单形状 MoE 首次调用最高快 **`2.74×`** |

### NVIDIA GeForce RTX 5090（`sm_120a`，170 SMs，1,792 GB/s GDDR7，838 TF MXFP8 @ 2407 MHz）
同会话实测冷拷贝基线（Cold-Copy Floor）：`1,515.1 GB/s`。同机 CUDA Graph `0.3.0` vs `V2` 对比（覆盖上游 Issue `#6`、`#12` 及硬化 `pytest -m perf` 套件）：

| 基准套件 / 负载 | 相对 `0.3.0` 对比 | 代表性实测数据 |
|---|---|---|
| **Issue #6：双卡 RTX 5090 PCIe Gen5 P2P（`fso.comm`，`M=1..64`）** | 相对 `0.3.0` NCCL 快 **2.45×–3.33×**（`fso.comm` 为 `V2` 新增） | 融合 `combine + all-reduce` 净增耗时：**`+1.79 µs`**（`M=1`，目标 `≤8`）、**`+2.25 µs`**（`M=8`，目标 `≤8`）、**`+4.04 µs`**（`M=32`，目标 `≤12`）、**`+6.50 µs`**（`M=64`，目标 `≤16`）；双卡逐位一致、零原子操作、BusBW 达 **`50.1 GB/s`**（PCIe Gen5 上限 `55.6 GB/s` 的 `90.2%`） |
| **Issue #6：Qwen3.5-35B-A3B Family C EP=2（`E_local=128`，`M=1..8192`）** | **EP=2 10 / 10 全胜（`1.06×–1.11×`）** | `M=32`：**`144.91 µs`（`1,693 GB/s` = GDDR7 标称的 `94.5%`，`1.11×`）**；`M=64`：**`1,677 GB/s`（`1.09×`）**；`M=8192`：**`326.7 TFLOPS`（`1.06×`）** |
| **Issue #12：TP2 LLM 投影与 48 层 Decode（`M=1, 32`）** | **`M=32` 全项全胜 `1.05×–1.21×`**；**`M=1` `bf16 x` `1.08×`** | `qkv_tp2 M=32`：**`6.16 µs`（`1.21×`，`bf16 x`）/ `5.12 µs`（`1.07×`，`2b`）**；`o_tp2 M=32`：**`6.18 µs`（`1.21×`）**；48L `M=32`：**`592.6 µs`（`1.21×`，相对 cuBLAS `-38.6%`）** / producer **`542.6 µs`（`1.15×`）** / 全 2b **`463.2 µs`（`1.06×`）**；`decode_bf16x_16x2560x4096`：**`9.94 µs`（`1.10×`）** |
| **MXFP8 Attention（Prefill / Paged Prefill / Paged Decode）** | Prefill/Paged **1.02×–1.82×**，Decode **1.05×–2.80×** | `decode B=1 KV=4096 D=256`：**`16.82 µs`（`2.80×`）**；`decode B=16 D=256`：**`1,589 GB/s`（标称 `88.7%`）**；`paged_prefill D=128`：**`371.7 TFLOPS`（`1.82×`）**；`prefill D=256`：**`384.9 TFLOPS`（`1.38×`）** |
| **量化（`q128×128`）** | 相对 `0.3.0` 快 **`4.63×`** | `q128x128 [16384×4096]`：**`177.5 µs`（`1,135 GB/s`）** vs `820.9 µs`（`245 GB/s`） |

### NVIDIA B300 SXM6 AC（`sm_103`，148 SMs，8.0 TB/s HBM3e，4,927.3 TF FP8 @ 2032 MHz）
同会话实测冷拷贝基线：`6.33 TB/s`（标称 8.0 TB/s 的 `79.1%`）。同机 CUDA Graph `0.3.0` vs `V2` 对比（覆盖上游 Issue `#12`、`#13` 全量 34 个 MoE 负载 + 195 层音频塔 + 48 层 LLM Decode 与硬化 `pytest -m perf`）：

| 算子族 / 负载 | 相对 `0.3.0` / `cuBLAS` 对比 | 代表性实测数据 |
|---|---|---|
| **Issue #13：Family B Uniform（`E=128, M=1..8192`）** | **10 / 13 胜（`1.02×–1.09×`）** | `M=64`：**`97.78 µs`（`6,032 GB/s` = 拷贝基线 `95.3%`，`1.04×`）**；`M=1280`（pointer-array）：**`144.57 µs`（`668.4 TF`，`1.09×`）**；`M=2048`：**`176.49 µs`（`876.1 TF`，`1.07×`）** |
| **Issue #13：Zipf 偏斜（`s=0.451` / `s=1.2`）、Padded、EP=2 与 Family C** | **Zipf 6/7 胜（`1.02×–1.10×`）**、**`B_ep2 M=1024` `1.25×`**、**Fam C `1.02×–1.07×`** | `B_ep2 (E_local=64) M=1024`：**`77.07 µs`（`502.8 TF`，`1.25×`）**；`zipf:1.2 M=1024`：**`136.96 µs`（`1.10×`）**；`zipf:0.451 M=2048`：**`907.8 TF`（`1.08×`）**；`padded 512\|1`：**`21.54 µs`（pad 开销 `+22.7%` vs `0.3.0` `+35.0%`，`1.02×`）** |
| **Issue #12：48 层 LLM Decode 与投影（`qkv`、`o`）** | **48L `bf16 x` `1.01×–1.05×`（`M=1,16,48,64`）**，`qkv M=2048` **`1.03×`**，`o M=48/64/8192` **`1.01×–1.03×`** | `o M=48`（`bf16 x`）：**`6.16 µs`（`1.06×`）**；`qkv M=64`（`bf16 x`）：**`5.99 µs`（`1.05×`）**；`o M=2048`（`2b`，单波 `256×256`）：**`15.85 µs`（相对 cuBLAS `-28.8%`）**；`48L M=1`：**`506.3 µs`（相对 cuBLAS `-28.3%`）** |
| **Issue #12：完整 195 层音频塔（单张 CUDA Graph，`M=78..1079`）** | `M=1079` 推荐组合 **`1.02×`**，`fso_direct_bf16` **`1.01×–1.02×`**（`5/6` 档），`fso_old_chain` **`1.05×–1.06×`** | 双缓冲 `cp.async` 零冲突 `sRes` 在 `M=1079` 端到端再降 `-71..-73 µs`：推荐组合 **`1,521.2 µs`（`229k`，相对 cuBLAS `-21.7%`）**；`M=533` **`1,171.4 µs`**（`-15.7%`）；`M=117` **`804.5 µs`**（`-25.6%`） |
| **量化（`q128×128`）与零冷启动 JIT** | **`9.10×`**（`q128×128 [16384×4096]`）、**零运行时 JIT** | `q128x128 [16384×4096]`：**`107.7 µs`（`1,869 GB/s`）** vs `979.9 µs`（`205 GB/s`）；首次 `dense.linear`：**`617.5 ms`**（仅一次 `dlopen`）vs `0.3.0` ~30–40 s 冷 JIT |

---

## 快速开始

### 1. 环境依赖

- **运行时**：Python `>= 3.10`、CUDA `13.0+`、PyTorch `>= 2.11`、`apache-tvm-ffi >= 0.1.11`
- **仅构建期（AOT 编译）**：`nvidia-cutlass-dsl`（运行时完全不导入）+ CUDA Toolkit（Gate 6 需 `cuobjdump`）

### 2. 纯 CPU 离线 AOT 构建与 7 道门禁校验

编译阶段完全不需要占用 GPU：

```bash
# 编译 H200 (sm_90a — 117 个内核)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_90a --jobs 16

# 编译 B200 / B300 (sm_100f — 77 个内核)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_100f --jobs 12

# 编译 RTX 5090 (sm_120a — 75 个内核)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_120a --jobs 16

# 运行全部 7 道静态、契约、导入、AST、ELF 二进制与零死核门禁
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

## 测试、7 道 CI 门禁与安全审计

- **7 道自动化构建门禁（`CUDA_VISIBLE_DEVICES="" python3 build/gates.py`）**：
  1. **Gate 1 — 契约快照**：精确对齐 59 个 `torch.ops` schema、85 个函数签名、`__all__` 导出表与 5 个 `FakeTensor` 注册（`contracts/0.3.0/`）。
  2. **Gate 2 — 冻结 `0.3.0` 公共接口测试**：直接执行未修改的 `contracts/0.3.0/tests/test_public_surface.py`。
  3. **Gate 3 — 纯净导入检查**：验证 `python3 -W error::DeprecationWarning -c 'import fish_scales_ops'` 零 `cutlass`、零 `tvm_ffi`、零 CUDA 初始化。
  4. **Gate 4 — 调优策略表对齐**：用 `spec/tuning_schema.py` 严格校验 `tuned/{sm90a,sm100,sm120a}.json`。
  5. **Gate 5 — 宿主路由 AST 静态检查**：检查 `_ops/` 路由代码卫生，杜绝隐藏运行时 JIT。
  6. **Gate 6 — 内嵌 ELF 二进制与 SASS 审计**：对每个 `.o` 内嵌 CUDA ELF 执行 `cuobjdump -res-usage`（全部 **269** 个 cubin `STACK=0, LOCAL=0, REG<=cap`），核验全集 cubin SHA256 唯一性及 `sm_90a` SASS stage-release（`UNWAITED=0`）。
  7. **Gate 7 — Manifest 可达性门禁（零死核）**：静态核验全部 manifest 内核（`sm_90a` 117、`sm_100f` 77、`sm_120a` 75 — **0 不可达**）均被实时 `_ops/` 分发路径引用，杜绝冗余死核入库。
- **硬化模块化 Pytest 与契约测试**：`tests/`（`tests/utils/{check,bench}.py`、`tests/cpu/`、`tests/{quant,dense,moe,attention,comm}/`）强制执行逐行 `max_row_rel_l2` 约束、反量化纯 FP64 精确 GEMM 校验、计时后全轮换槽位原地 OOD 篡改 CUDA Graph replay（`rl2 <= 1e-3 & cos >= 0.99999`）及 `0.3.0` 对齐；`contracts/0.3.0/tests/` 保留完整冻结契约集。
- **独立 KDA 对抗式审计与 10/10 闭环修复**：完整的 A–H 检查项、6 道 Verifier 防线、纯 FP64/OOD/千次 TMA 泄漏探针以及全部 7 项确认缺陷的硅片验证修复记录（SM120 `0x7F` KV 尾槽 V 清理、`softmax_scale==0.0`、`R2-C1` 展开式 softmax；SM100 `Sm100MoEFusedFc1Fc2Gemm` 224 线程 `mSched` 重置、`linear_fp8` 16B residual 对齐、`repack_mxfp8_scales` 128×4 原子布局与 `K==0` 一致处理）详见 [docs/hack-audit.md](docs/hack-audit.md)、[docs/hack-audit-sm100.md](docs/hack-audit-sm100.md) 与 [docs/hack-audit-sm90.md](docs/hack-audit-sm90.md)。
- **合法输入与并发规范**：
  - 全系列 Dense 入口对 `K == 0` 行为保持一致（在零矩阵乘结果上精确执行 epilogue）。
  - `quantize_1x32*` 块内 amax 遵循 IEEE `maxNum` 语义：含有限值与 `NaN` 的块在 FP8 输出中保留 `NaN`（`0x7F`）；`±Inf` 饱和至最大有限 FP8（`±448 × 2^127`）。
  - 按设备复用的 scratch 缓冲池（`_core/buffers.py`、`_core/workspace.py`）面向单流顺序执行及 CUDA Graph 场景；同卡多流并发调用同一工作区时需由调用方做流间同步。
  - 在 `sm_120a` 上，Hybrid Stream-K `linear` 与纯 Data-Parallel `linear_quantized` 可能因 FP32 分块归约顺序存在极小差异（`rel_l2 <= 1.5e-4`）；设置 `FSO_DISABLE_STREAMK=1` 可获得逐位一致的 DP 归约结果。

---

## 文件目录层次详解

```text
.
├── build/                                   # 离线纯 CPU AOT 编译系统与 7 道门禁
│   ├── aot_build.py                         #   隔离 spawn 子进程 CuTe-DSL -> .o/.cubin -> .so 链接器 + 内容哈希缓存
│   ├── gates.py                             #   7 道自动化 CI 门禁（契约/接口/导入/调优表/AST/ELF/零死核可达性）
│   ├── manifest.py                          #   汇总 sm_120a 全量 manifest（75 个内核）
│   ├── manifest_{dense,moe,attn,comm}.py    #   按算子族拆分的 sm_120a KernelSpec 与占位张量构造工厂
│   ├── manifest_sm100.py                    #   B200/B300 sm_100f/sm_103a manifest（77 个内核）
│   └── manifest_sm90.py                     #   H200 sm_90a manifest（117 个内核）
│
├── kernels/                                 # 纯 Python CuTe-DSL GPU 内核源码（仅构建期读取）
│   ├── common/                              #   跨架构共享 CuTe-DSL 原语（quant_math, epilogue, mma_sm120, sync）
│   ├── sm90/                                #   H200 sm_90a（117 个内核，与 Blackwell 严格隔离）
│   │   ├── common.py                        #     WGMMA / TMA / DSMEM 公共辅助与 stage-release 原语
│   │   ├── quant.py                         #     1×128 与 128×128 FP8 量化及排序 gather
│   │   ├── dense_gemm.py                    #     TWO_SETS TMA+WGMMA、Swap-AB、簇内 DSMEM Split-K
│   │   ├── moe_glue.py                      #     Router topk、compact/sorted 路由构建、combine
│   │   └── moe_gemm.py                      #     5 族分组 WGMMA（2×1×1 Split-Gate/Up、2-WG SwiGLU、masked）
│   ├── sm100/                               #   B200/B300 sm_100f/sm_103a（77 个内核）
│   │   ├── quant.py                         #     MXFP8/BSFP8 量化与 128×4 原子缩放因子重排
│   │   ├── bs_gemm.py                       #     tcgen05 UMMA Peak GEMM（双缓冲 cp.async sRes）与融合 Quant-Out
│   │   ├── smallm_gemm.py                   #     Swap-AB DSMEM Split-K（s2/s4）与 Persistent 小 M 内核
│   │   ├── epi_math_f32x2.py                #     向量化 f32x2 GELU / bias / BF16 解包 epilogue 数学库
│   │   ├── moe_glue_sm100.py                #     8-CTA DSMEM 聚类路由、slot-tile 构建器、零 SMEM Combine
│   │   ├── moe.py                           #     7-Warp Fused FC1+FC2、Slot Decode 与 128×{128,192,256} Prefill MoE
│   │   └── _vendor/flashinfer_sm100_blockscaled/  # Apache-2.0 上游 SM100 基础模板及 TRIM.diff
│   └── sm120/                               #   RTX 5090 sm_120a（75 个内核）
│       ├── quant.py                         #     1×32 / 1×128 / 128×128 量化与 UE8M0 缩放因子重排
│       ├── dense_{mxfp8,bsfp8,smallm}.py    #     QMMA.SF Hybrid Stream-K、32×64 小 M、Split-K 与 BSFP8/BF16 GEMM
│       ├── moe_{glue,grouped}.py            #     8-CTA 聚类路由 + WS 3D-TMA decode/prefill/masked/compact MoE
│       ├── attn_{prefill,paged_prefill,decode_paged}.py  # D=32..256 MXFP8 Flash Attention（展开 Softmax + 尾部 V 清理）
│       └── comm_p2p.py                      #     PCIe Gen5 P2P all_reduce、reduce_scatter 与融合 moe_combine_p2p[_rmsnorm]
│
├── python/fish_scales_ops/                  # 运行时 Python 包（零 cutlass / 零运行时 JIT）
│   ├── __init__.py                          #   包入口（fso.comm 惰性加载，保证纯净导入）
│   ├── _arch.py, _env.py, _build_info.py    #   SM 架构探测、环境变量开关、构建元信息
│   ├── _core/                               #   共享运行时引擎
│   │   ├── loader.py                        #     惰性 dlopen(libcute_dsl_runtime.so) + tvm_ffi.load_module + ArchDispatcher
│   │   ├── device_ctx.py                    #     按设备缓存硬件参数与调优策略句柄
│   │   ├── buffers.py, workspace.py         #     CUDA Graph 安全的按卡 scratch 与 Stream-K/MoE 工作区池
│   │   ├── routing.py, config.py            #     参数化混合路由器与经 Schema 校验的 JSON 加载器
│   │   └── fast_divmod.py                   #     宿主侧魔数快速整除辅助函数
│   ├── _ops/                                #   纯 Python torch.library 算子分发与实现层
│   │   ├── register.py                      #     59 个 op schema 与 5 个 FakeTensor 注册（支持 fullgraph compile）
│   │   ├── _align.py, _*_ops.py             #     Schema 入口适配与内存对齐保护
│   │   ├── quant/{base,sm90,sm100,sm120}.py #     分架构量化算子发射器
│   │   ├── dense/{base,sm90,sm100,sm120}.py #     分架构 Dense GEMM 帕累托路由与发射器
│   │   ├── moe/{base,sm90,sm100,sm120}.py   #     分架构 MoE 路由、分组 GEMM 与 Combine 发射器
│   │   ├── attention/{base,sm90,sm100,sm120}.py  # MXFP8 Attention 分发与非 SM120 拒绝/回退路径
│   │   └── comm/{base,sm120}.py             #     双卡 P2P 通信上下文准备与发射
│   ├── dense/, moe/, attention/, comm/      #   面向用户的高层 Python API 模块
│   ├── compat/, gemm/                       #   0.3.0 兼容层与历史弃用别名
│   ├── _lib/                                #   （构建产物，gitignored）编译后的 libfso_kernels_*.so 与元数据 JSON
│   └── include/fso/activation_contract.h    #   自动生成的 C 激活枚举契约头文件
│
├── tuned/                                   # 离线调优路由策略表（sm90a.json, sm100.json, sm120a.json）
├── spec/                                    # 算子 schema、量化契约与调优表 JSON schema 定义
├── contracts/0.3.0/                         # 冻结 0.3.0 契约快照（schema/签名/架构矩阵）与 31 个回归测试
├── tests/                                   # 硬化模块化 Pytest 测试套件
│   ├── conftest.py, utils/{arch,bench,check,inputs,refs,subproc_030}.py
│   ├── cpu/                                 #   零 GPU 单元测试、纯净导入、路由与 schema 校验
│   └── {quant,dense,moe,attention,comm}/    #   分算子族 FP64/OOD/CUDA Graph 正确性与 Roofline 性能基准
├── bench/                                   # 独立冷 L2 MBU 与双时钟 MFU 基准脚本
├── runs/audit/                              # 独立 KDA 对抗式 FP64/OOD/TMA 泄漏/入图篡改探针脚本
├── tools/                                   # 契约快照工具、冷启动基准与分阶段验收脚本
└── docs/                                    # 架构图（architecture.png）、H200 H0–H4 验收报告与 KDA 审计报告
```

### 各层职责与隔离边界总览

| 目录层级 | 执行阶段 | 核心职责 | 工程隔离约束 |
|---|---|---|---|
| `kernels/` + `build/` | **仅离线构建期**（CPU） | CuTe-DSL 内核实现、并行 AOT `.o`/`.so` 编译链接与 7 道 ELF/可达性门禁 | 运行时严禁导入；`kernels/sm90/` 与 Blackwell 严格物理隔离 |
| `python/fish_scales_ops/_core/` | **运行时** | 惰性 `dlopen` + TVM-FFI 加载、设备上下文、图安全工作区池与策略加载 | 零 `cutlass` 导入；`tvm_ffi` 仅在首次 GPU 发射时惰性载入 |
| `python/fish_scales_ops/_ops/` | **运行时** | `torch.library` schema 与 `{base,sm90,sm100,sm120}` 分架构帕累托路由 | 所有 manifest cubin 必须在此可达（Gate 7 强制把关） |
| `python/fish_scales_ops/{dense,moe,attention,comm,compat}/` | **运行时** | 面向推理框架的稳定公共接口与 `0.3.0` 向后兼容层 | 严格冻结对齐 `contracts/0.3.0/`（Gate 1–2 强制把关） |
| `tuned/` + `spec/` | **构建 & 运行时** | 外置调优阈值、tile 切换边界与量化/激活枚举契约 | 由 Gate 4 自动做 Schema 校验，消除隐蔽魔法常量 |
| `tests/` + `contracts/` + `runs/audit/` + `bench/` | **质量与性能验证** | 硬化 FP64/OOD/CUDA Graph 正确性、冷 L2 MBU / 双时钟 MFU 基准与 KDA 探针 | 子进程隔离 `0.3.0` 对照（`subproc_030.py`）+ 计时后篡改 replay 复验 |

---

## 开源协议

本项目基于 **Apache License 2.0** 协议发布（见 `python/pyproject.toml`）。`kernels/sm100/_vendor/flashinfer_sm100_blockscaled/` 下的 SM100 基础模板保留上游 Apache-2.0 `LICENSE` 与 `TRIM.diff`。
