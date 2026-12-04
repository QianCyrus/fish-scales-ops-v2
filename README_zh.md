# fish-scales-ops (V2)

[English](README.md) | [简体中文](README_zh.md) | [基准评测与全平台实测报告](bench/README_zh.md)

基于 **纯 CuTe-DSL + 离线纯 CPU AOT + TVM-FFI + 纯 Python `torch.library`** 架构构建的新一代 GPU 算子库（`V2` 分支），完整覆盖 NVIDIA Hopper（**H200 `sm_90a`**）与 NVIDIA Blackwell（**B200 / B300 `sm_100f` / `sm_103a`**、**RTX 5090 `sm_120a`**）。

**fish-scales-ops V2** 实现了 **100% `0.3.0` 公共 API 与契约对齐**（59 个 `torch.ops` schema、85 个函数签名、`torch.compile(fullgraph=True)`、以及首次调用即可安全进入 CUDA Graph capture），同时彻底移除了 C++ CUDA 扩展编译与运行时 NVRTC/JIT，通过 **Gate 7 静态可达性门禁** 保证全库 **269** 个交付内核**零死核、零冗余基线核**，且 `import fish_scales_ops` 时**零 `cutlass` / `tvm_ffi` 导入**。

---

## 核心特性

- **纯 CuTe-DSL 离线 AOT，零运行时 JIT**：全部 **269** 个帕累托最优 GPU 内核均以纯 Python **CuTe-DSL** 编写，在纯 CPU 环境（`CUDA_VISIBLE_DEVICES=""`）下通过隔离 `spawn` 进程并行编译，经 **TVM-FFI** 链接为分架构动态库（`libfso_kernels_sm90a.so`、`libfso_kernels_sm100.so`、`libfso_kernels_sm120a.so`），彻底告别运行时 C++ 编译与首次调用几十秒的 JIT 卡顿。
- **纯净秒级导入 & 首次 CUDA Graph 安全**：`import fish_scales_ops` 不触发任何 `cutlass` / `tvm_ffi` 导入且零 `DeprecationWarning`；首次算子调用时按设备架构惰性 `dlopen` + `tvm_ffi.load_module`（`ArchDispatcher`），无需 eager 预热即可直接进行 CUDA Graph capture（H200 冷启动入图提速 `35.5×`，B300 首次调用仅 `~0.62 s` vs `0.3.0` 的 `30–40 s` 冷 JIT）。
- **模块化 `_ops` 分发 & 参数化帕累托多区间路由**：分架构后端清晰组织在 `_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py` 下，tile 切换阈值、Split-K/Stream-K 策略、PDL 开关与 batch-invariance 规则全部外置到经 schema 校验的 JSON 配置表（`tuned/{sm90a,sm100,sm120a}.json`），杜绝黑盒 C++ 硬编码。
- **7 道自动化门禁 & 独立 KDA 对抗式审计**：所有编译产物均直接从 `.o` 内嵌 CUDA ELF 做 `cuobjdump` 审计（硬性要求 `STACK=0, LOCAL=0, REG<=cap`、全集 cubin SHA256 唯一、`sm_90a` SASS stage-release 核验，以及 **Gate 7 静态 Manifest 可达性检查，确保 0 死核**），并参照 [NVlabs/kda](https://github.com/NVlabs/kda) 经独立审计员通过纯 FP64 参考、OOD/极值输入与计时后原地篡改 CUDA Graph replay 全量验证。

---

## 项目架构设计

![fish-scales-ops 架构图](docs/architecture.png)

### 为什么这样设计？（核心架构理念）

传统跨架构 GPU 算子库普遍面临三大工程瓶颈：(1) C++ 模板爆炸导致的漫长编译与工具链强耦合，(2) 线上推理节点首次调用 20–40 秒的 NVRTC/JIT 冷启动卡顿，以及 (3) 调度启发式规则与底层核代码搅在一起、难以维护。**fish-scales-ops V2** 通过严格的 **四层解耦设计**，把**离线构建编译**、**运行时 FFI 加载**、**数据驱动路由**与**冻结公共契约**彻底分离：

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
3. **帕累托多区间路由设计（为何是多核帕累托前沿，而非单核或冗余基线？）**：
   - 推理工作负载横跨截然不同的硬件瓶颈区间，单个通用内核会损失 2–4× 性能；因此每个架构仅保留**最小帕累托前沿集合**：
     - **Decode 小 Batch（`M <= 64`，访存受限）**：采用 Swap-AB + 簇内 DSMEM Split-K（`sm_90a`/`sm_100f`）或 Warp-Specialized Small-M / 单发射 `32×64`（`sm_120a`）。
     - **中 `M` 单波满载区间**：1-SM / 2-SM 单波 tile（`128×64`、`128×128`、`256×128`、`256×256_st`），配合双缓冲 `cp.async` + 零 Bank 冲突 `sRes` 残差预取与融合量化输出（`linear_quantized`）。
     - **Prefill 大 `M`（算力受限）**：Persistent CLC / `TWO_SETS` TMA+WGMMA / Hybrid Stream-K，直逼双时钟峰值 MFU。
   - **零死核 / 零冗余基线核（Gate 7 强约束）**：所有被帕累托支配或仅作历史基线的 cubin 均已彻底裁剪，并由 **Gate 7（`gate_manifest_reachability`）** 在每次构建时静态校验 100% 路由可达性。
4. **构建期与运行期彻底解耦**：
   - `nvidia-cutlass-dsl`（`cutlass.cute`）仅在离线纯 CPU 构建期（`CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py`）使用。
   - 每个内核在完全隔离的 `spawn` 子进程中编译（`max_tasks_per_child=1`、独立 dump/cache 目录、基于源码与 manifest 的 SHA256 内容哈希缓存），杜绝跨核缓存污染。

---

## 算子全景清点（5 大算子族，共 269 个帕累托最优 AOT 内核）

### 1. 五大算子族与公共 Python 接口

| 算子族 | 公共 API 入口（`python/fish_scales_ops/`） | 支持格式与融合能力 | 各架构核数（`sm_90a` / `sm_100f` / `sm_120a`） | 底层内核特化谱系 |
|---|---|---|---|---|
| **1. 量化与格式重排**（`quant`） | `fso.dense.quantize_activation`、`fso.compat.{quantize_1x32_fp8, quantize_1x128_fp8[_packed], quantize_128x128_fp8, silu_chunk_mul_quantize_1x32[_grouped][_out]_fp8, quantize_1x32_grouped_gather[_out]_fp8, repack_fp8_{act,wgt}_scales}` | `1×32` MXFP8（UE8M0）、`1×128` 与 `128×128` Block-FP8、融合 SwiGLU 量化、MoE 分组/排序 gather 量化、`128×4` 原子与逐行 scale 重排 | `8` / `14` / `10`（**32 个核**） | 向量化 packed / narrow / wide / grouped / sorted 量化器（`q128×128` 在 5090 快 `4.63×`、B300 快 `9.10×`） |
| **2. Dense 矩阵乘**（`dense`） | `fso.dense.{prepare_weight, linear, linear_quantized, activation_contract, supported, describe}`、`fso.compat.{linear_mxfp8, linear_fp8, linear_qx, linear_bf16}` | `MXFP8`（`e4m3×e4m3` UE8M0）、`Block-FP8`（`1×128 × 128×128`）、`BF16`；融合 `bias`、`residual`、`gelu_erf`、`silu` 及融合输出 MXFP8 量化（`linear_quantized`）；支持 `K==0` 与非对齐残差安全保护 | `78` / `44` / `20`（**142 个核**） | **sm_90a**：`TWO_SETS` TMA+WGMMA + Swap-AB + DSMEM Split-K；**sm_100f**：`tcgen05` UMMA 单波/CLC Peak + 双缓冲 `cp.async` `sRes` + 1-WG Quant-Out + Swap-AB Split-K（`s2/s4`）；**sm_120a**：`QMMA.SF` Hybrid Stream-K + 单发射 `32×64` + Small-M + Split-K + BSFP8/BF16 |
| **3. 分组 MoE**（`moe`） | `fso.moe.{prepare_experts, layer, transient_bytes, supported, describe}`、`fso.compat.{moe_router_topk, moe_topk_from_logits, moe_build_routing[_compact], moe_build_sorted, moe_combine[_sorted], moe_layer_*, linear_{fp8,mxfp8}_grouped_{masked,contiguous,compact}[_swiglu|_combine]}` | Top-K 路由（`f32`/`bf16`）、compact/sorted/slot-tile 调度、`-1` 填充桶与 EP=2 远端专家跳过、融合 FC1+SwiGLU+Quant、7-Warp 融合 FC1+FC2（`sm_100f`）、融合 FC2+Combine、`FSO_BATCH_INVARIANT=1`（`sm_90a`） | `31`（`11` 胶水 + `20` WGMMA） / `19` / `28`（**78 个核**） | **sm_90a**：5 族 WGMMA（`Cluster 2×1×1` Split-Gate/Up、2-WG SwiGLU、masked）；**sm_100f**：8-CTA DSMEM 聚类路由、7-Warp Fused FC1+FC2（224 线程 `mSched` 清零）、Slot Decode、`128×{128,192,256}` Prefill；**sm_120a**：8-CTA 聚类路由、WS 3D-TMA decode/prefill/masked/compact |
| **4. MXFP8 Flash Attention**（`attention`） | `fso.attention.{flash_attn_fwd, mxfp8_fwd, mxfp8_paged_prefill_fwd, plan_paged_prefill, mxfp8_decode_paged_fwd, plan_decode_paged, pre_quantize_{q,k,v}, quantize_{q_ragged,q_grouped,kv_to_paged}, compute_{k,v}_chan_scale}` | 头维度 `D ∈ {32, 64, 128, 256}`、因果/非因果、大比例 GQA（支持 `Hq/Hkv > 16`）、变长分页 Prefill 与分页 KV-Cache Decode（Split-KV）、展开式 Softmax（免疫 `R2-C1`）、`0x7F` KV 尾槽 V 清理、支持 `softmax_scale==0.0`；非 `sm_120` 自动 SDPA 回退或明确拒绝 | `0` / `0` / `12`（**12 个核**） | 连续 Prefill（`D=32..256`）、变长分页 Prefill（`D=32..256`）、分页 Decode（`D=32..256`，含 Fat-CTA 与 Split-KV） |
| **5. 双卡 PCIe Gen5 P2P 通信**（`comm`，惰性加载） | `fso.comm.{prepare, workspace_bytes, supported, describe, all_reduce, reduce_scatter, moe_experts, moe_combine_reduce}` | 双卡 PCIe Gen5 P2P（同 PHB 桥接、兼容 `Exclusive_Process` 与 CUDA Graph）、零原子操作 push/pull、可选融合 `residual + RMSNorm`、融合 `moe_combine + P2P all_reduce`（双卡逐位一致） | `0` / `0` / `5`（**5 个核**） | `p2p_selftest`、`p2p_allreduce`、`p2p_allreduce_rmsnorm`、`moe_combine_p2p`、`moe_combine_p2p_rmsnorm` |

### 2. 分架构离线 AOT 动态库清单

| 目标 GPU | 编译目标 | 动态库 | AOT 内核数 | 覆盖算子族 | 二进制门禁验收 |
|---|---|---|---:|---|---|
| **H200**（`sm_90`） | `sm_90a` | `libfso_kernels_sm90a.so` | **117** | Quant (8)、MoE Glue (11)、Dense (78)、MoE WGMMA (20) | `117/117` `STACK=0, LOCAL=0, UNWAITED=0`，`0` 不可达 |
| **B200 / B300**（`sm_100` / `sm_103`） | `sm_100f` / `sm_103a` | `libfso_kernels_sm100.so` | **77** | Quant (14)、Dense (44)、MoE (19) | `77/77` `STACK=0, LOCAL=0`，`0` 不可达 |
| **RTX 5090**（`sm_120`） | `sm_120a` | `libfso_kernels_sm120a.so` | **75** | Quant (10)、Dense (20)、MoE (28)、Attention (12)、P2P Comm (5) | `75/75` `STACK=0, LOCAL=0`，`0` 不可达 |
| **合计** | — | 3 份 `.so` 动态库 | **269** | 全部 5 大算子族 | **269 / 269 个 cubin 全通 7 道 CI 门禁** |

---

## 实测性能亮点（诚实冷 L2 MBU & 双时钟 MFU）

> 完整评测背景、硬件理论上限、冷拷贝基线、Issue `#6` / `#12` / `#13` 逐表数据及运行命令详见 **[bench/README_zh.md](bench/README_zh.md)**（[English](bench/README.md)）。

所有访存型基准均强制在 CUDA Graph 内采用 **冷 L2 缓冲区轮换**（`>= 2×..5×` L2），实时采样 SM 频率并执行计时后原地 OOD 篡改 replay 复验。

### NVIDIA H200 SXM5（`sm_90a`，4.80 TB/s HBM3e，冷拷贝基线 4.145 TB/s，1,979 TF FP8）
Stage H4 完整验收（`31/31` 冻结契约、`74/74` 架构矩阵精确对齐）见 [docs/h4_sm90_report.md](docs/h4_sm90_report.md) 与 [docs/hack-audit-sm90.md](docs/hack-audit-sm90.md)：

| 基准套件 / 算子域 | 相对 `0.3.0` 对比 | 代表性实测数据 |
|---|---|---|
| **MoE 端到端（全部 9 套官方套件，139 cells）** | **129 / 139 胜（`92.8%`）**，**几何均值 `-3.27%`**（9/9 套件全胜） | `fso_30a3 M=64`：**`3,978.5 GB/s`（96.0% 拷贝基线 MBU）**；`M=8192`：**`662.4 TF`**（`-11.4%`） |
| **Dense（`dense_A` / `dense_B` / `dense_C`）** | `63/95`、`24/34`、`71/102` 胜（中位 `-1.94%..-3.51%`） | `cubic_4096`：**`1,397 TFLOPS`（`70.6%` MFU）**；`dense_A`：**`3.17 TB/s`**（`76.4%` CF-MBU） |
| **Quant & MoE 胶水（60 个微形状）** | 几何均值 **`1.04×`** | `moe_topk` **`1.224×–1.613×`**，`silu_chunk_mul_quantize_1x128_sorted` **`1.036×–1.212×`** |
| **冷启动与推理 CUDA Graph 捕获** | **零运行时 JIT** | 12 档 Dense 入图：**`0.75 s`** vs `26.61 s`（**`35.5×`**）；12 档 MoE：**`0.90 s`** vs `3.07 s`（**`3.41×`**） |

### NVIDIA GeForce RTX 5090（`sm_120a`，1,792 GB/s GDDR7，冷拷贝基线 1,515.1 GB/s，838 TF MXFP8）

| 基准套件 / 负载 | 相对 `0.3.0` 对比 | 代表性实测数据 |
|---|---|---|
| **Issue #6：双卡 RTX 5090 PCIe Gen5 P2P（`fso.comm`，`M=1..64`）** | 相对 `0.3.0` NCCL 快 **`2.45×–3.33×`** | 融合 `combine + all-reduce` 净增：**`+1.79 µs`**（`M=1`，目标 `≤8`）、**`+2.25 µs`**（`M=8`）、**`+4.04 µs`**（`M=32`）、**`+6.50 µs`**（`M=64`）；逐位一致、`0` 原子操作、BusBW **`50.1 GB/s`**（PCIe Gen5 上限 `90.2%`） |
| **Issue #6：Qwen3.5-35B-A3B Family C EP=2（`E_local=128`）** | **EP=2 10 / 10 全胜（`1.06×–1.11×`）** | `M=32`：**`144.91 µs`（`1,693 GB/s` = GDDR7 标称 `94.5%`，`1.11×`）**；`M=8192`：**`326.7 TF`（`1.06×`）** |
| **Issue #12：TP2 LLM 投影与 48 层 Decode（`M=1, 32`）** | **`M=32` 全项全胜 `1.05×–1.21×`**；**`M=1` `bf16 x` `1.08×`** | `qkv_tp2 M=32`：**`6.16 µs`（`1.21×`）**；`o_tp2 M=32`：**`6.18 µs`（`1.21×`）**；48L `M=32`：**`592.6 µs`（`1.21×`，`-38.6%` vs cuBLAS）**；`decode_bf16x_16x2560x4096`：**`9.94 µs`（`1.10×`）** |
| **MXFP8 Attention（Prefill / Paged Prefill / Paged Decode）** | Prefill **1.02×–1.82×**，Decode **1.05×–2.80×** | `decode B=1 KV=4096 D=256`：**`16.82 µs`（`2.80×`）**；`paged_prefill D=128`：**`371.7 TF`（`1.82×`）**；`prefill D=256`：**`384.9 TF`（`1.38×`）** |
| **量化（`q128×128`）** | 相对 `0.3.0` 快 **`4.63×`** | `q128x128 [16384×4096]`：**`177.5 µs`（`1,135 GB/s`）** vs `820.9 µs`（`245 GB/s`） |

### NVIDIA B300 SXM6 AC（`sm_103`，8.0 TB/s HBM3e，冷拷贝基线 6.33 TB/s，4,927.3 TF FP8）

| 算子族 / 负载 | 相对 `0.3.0` / `cuBLAS` 对比 | 代表性实测数据 |
|---|---|---|
| **Issue #13：Family B Uniform（`E=128, M=1..8192`）** | **10 / 13 胜（`1.02×–1.09×`）** | `M=64`：**`97.78 µs`（`6,032 GB/s` = 拷贝基线 `95.3%`，`1.04×`）**；`M=1280`：**`144.57 µs`（`1.09×`）**；`M=2048`：**`176.49 µs`（`876.1 TF`，`1.07×`）** |
| **Issue #13：Zipf 偏斜、Padded、`B_ep2` 与 Family C** | **Zipf 6/7（`1.02×–1.10×`）**、**`B_ep2 M=1024` `1.25×`**、**Fam C `1.02×–1.07×`** | `B_ep2 M=1024`：**`77.07 µs`（`502.8 TF`，`1.25×`）**；`zipf:1.2 M=1024`：**`136.96 µs`（`1.10×`）**；`padded 512\|1`：**`21.54 µs`（`+22.7%` pad vs `+35.0%`，`1.02×`）** |
| **Issue #12：48 层 LLM Decode 与投影（`qkv`、`o`）** | **48L `bf16 x` `1.01×–1.05×`（`M=1,16,48,64`）**，`qkv M=2048` **`1.03×`**，`o M=48/64/8192` **`1.01×–1.03×`** | `o M=48`（`bf16 x`）：**`6.16 µs`（`1.06×`）**；`o M=2048`（`2b`，单波 `256×256`）：**`15.85 µs`（`-28.8%` vs cuBLAS）**；`48L M=1`：**`506.3 µs`（`-28.3%`）** |
| **Issue #12：完整 195 层音频塔（单张 CUDA Graph）** | `M=1079` 推荐组合 **`1.02×`**，`fso_direct_bf16` **`1.01×–1.02×`**（`5/6` 档），`fso_old_chain` **`1.05×–1.06×`** | 双缓冲 `cp.async` `sRes` 在 `M=1079` 端到端省 `-71..-73 µs`：推荐组合 **`1,521.2 µs`（`229k`，`-21.7%` vs cuBLAS）** |
| **量化（`q128×128`）与零冷启动 JIT** | **`9.10×`**、**零运行时 JIT** | `q128x128 [16384×4096]`：**`107.7 µs`（`1,869 GB/s`）**；首次 `dense.linear`：**`617.5 ms`** vs `0.3.0` ~30–40 s 冷 JIT |

---

## 软件工程管理与可维护性保障体系

要在三代 GPU 架构上长期演进 269 个底层核而不引入静默回归，必须用系统软件工程的方法治理算子库。本项目落地了 **6 大可维护性工程支柱**：

1. **契约先行与公共接口冻结（`contracts/0.3.0/` + Gate 1–2）**：
   - 将 `0.3.0` 全部公共契约（59 个 `torch.ops` schema、85 个函数签名、`__all__` 导出表、5 个 `FakeTensor` 注册、环境变量与架构支持矩阵）固化为可机检的 JSON/文本快照存放在 `contracts/0.3.0/`。
   - 任何无意的接口破坏、参数变更或弃用告警回归都会在**纯 CPU 阶段的 Gate 1–2 立即阻断**，无需等到上卡测试才发现。
2. **正交「算子族 × 架构」模块化与物理隔离**：
   - 运行时分发严格按 `(family, arch)` 正交切分：`_ops/{quant,dense,moe,attention,comm}/{base,sm90,sm100,sm120}.py`；跨族共享能力（惰性 TVM-FFI 加载器、图安全 scratch 缓冲池、`DeviceContext`、魔数整除、JSON 策略读取）全部收敛至 `_core/` 单一事实源，消除复制粘贴。
   - 内核源码严格对应 `kernels/{common,sm90,sm100,sm120}/`，其中 **`kernels/sm90/` 与 Blackwell 代码完全物理隔离**，确保针对 B300/5090 的迭代永远不会污染或破坏 H200 生产代码。
3. **配置驱动替代黑盒硬编码（`tuned/` + `spec/` + Gate 4）**：
   - tile 切换阈值、Split-K/Stream-K 边界、PDL 开关与 batch-invariance 策略全部外置到 `tuned/{sm90a,sm100,sm120a}.json`，并由 **Gate 4** 依据 `spec/tuning_schema.py` 做强 Schema 校验。
   - 激活函数枚举码以 `spec/quant_contract.py` 为唯一真相源，自动生成 C 头文件 `python/fish_scales_ops/include/fso/activation_contract.h`，杜绝跨语言常量漂移。
4. **可复现、完全隔离的纯 CPU 离线 AOT 构建（`build/aot_build.py` + Gate 3）**：
   - 编译全流程零 GPU 依赖（`CUDA_VISIBLE_DEVICES=""`）；每个内核在独立 `spawn` 子进程（`max_tasks_per_child=1`）与私有 dump/cache 目录中编译，基于源码、manifest 与 spec 的 SHA256 内容哈希实现精确增量缓存。
   - **Gate 3** 强制校验 `python3 -W error::DeprecationWarning -c 'import fish_scales_ops'` 零 `cutlass`、零 `tvm_ffi`、零 CUDA 初始化。
5. **7 道自动化 CI 质量门禁与零死核治理（`build/gates.py`）**：
   - **Gate 1（契约快照）** → **Gate 2（冻结 `test_public_surface.py`）** → **Gate 3（纯净导入）** → **Gate 4（调优表 Schema）** → **Gate 5（宿主路由 AST 检查）** → **Gate 6（`.o` 内嵌 CUDA ELF `cuobjdump -res-usage`：全部 269 核 `STACK=0, LOCAL=0, REG<=cap` + 全集 cubin SHA256 唯一 + `sm_90a` SASS `UNWAITED=0` 检查）** → **Gate 7（Manifest 静态可达性：0 死核 / 0 不可达 cubin）**。
   - Gate 7 从制度上杜绝“优化迭代后遗留废弃核导致 `.so` 膨胀与腐化”：凡从路由中淘汰的核必须同步从 manifest 清除。
6. **独立 KDA 对抗式审计、硬化回归测试与代码溯源**：
   - 参照 [NVlabs/kda](https://github.com/NVlabs/kda) 建立独立对抗审计闭环（[docs/hack-audit.md](docs/hack-audit.md)、[docs/hack-audit-sm100.md](docs/hack-audit-sm100.md)、[docs/hack-audit-sm90.md](docs/hack-audit-sm90.md)），覆盖纯 FP64 校验、`0x7F` KV 尾槽投毒、`softmax_scale==0.0`、`K==0`、非对齐残差、千次 TMA 泄漏与计时后全槽位 OOD 篡改 CUDA Graph replay。
   - 全部 7 项确认缺陷均已沉淀为永久回归用例写入 `tests/{cpu,quant,dense,moe,attention,comm}/`（含 `max_row_rel_l2`、`assert_dequant_fp64_close` 及 `tests/utils/subproc_030.py` 子进程 `0.3.0` 对照）。
   - 上游引入模板保留完整 `LICENSE`、`MANIFEST.md5` 与精简 `TRIM.diff`；临时基准脚本与原始输出严格隔离在 gitignored 的 `temp/` 中，保持主仓库历史清晰可追溯。

---

## 快速开始

### 1. 环境依赖

- **运行时**：Python `>= 3.10`、CUDA `13.0+`、PyTorch `>= 2.11`、`apache-tvm-ffi >= 0.1.11`
- **仅构建期（AOT 编译）**：`nvidia-cutlass-dsl`（运行时完全不导入）+ CUDA Toolkit（Gate 6 需 `cuobjdump`）

### 2. 纯 CPU 离线 AOT 构建与 7 道门禁校验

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

### 3. 安装与测试

```bash
pip install --no-build-isolation -e python
PYTHONPATH=python python3 -c "import fish_scales_ops as fso; print(fso.build_info())"

pytest tests/cpu/                  # 纯 CPU 单元测试、契约与路由检查（无需 GPU）
pytest tests/ -m "not perf"        # 目标 GPU 全量正确性与 0.3.0 对齐测试
pytest -m perf -v -s               # 冷 L2 MBU 与双时钟 MFU Roofline 基准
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

### MXFP8 Flash Attention（`fso.attention`，`sm_120a`）与双卡 P2P 通信（`fso.comm`，`sm_120a`）

```python
# Attention (sm_120a)
out = fso.attention.mxfp8_fwd(q, k, v, causal=True)

# 双卡 PCIe Gen5 P2P 集合通信 (sm_120a)
comm = fso.comm.prepare(world_size=2, rank=rank, max_tokens=4096, hidden=2048)
y = fso.comm.all_reduce(x, comm, residual=res, norm_weight=gamma)
```

---

## 合法输入与并发规范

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
├── bench/                                   # 冷 L2 MBU & 双时钟 MFU 基准套件与中英文评测文档 bench/README{,_zh}.md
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
