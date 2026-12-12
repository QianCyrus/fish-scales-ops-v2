# fish-scales-ops (V2)

[English](README.md) | [简体中文](README_zh.md) | [基准评测与指标说明](bench/README_zh.md) | [全平台性能对比总表](bench/BENCHMARK_SUMMARY.md)

基于 **纯 CuTe-DSL + 离线纯 CPU AOT + TVM-FFI + 纯 Python `torch.library`** 架构构建的新一代 GPU 算子库，完整覆盖 NVIDIA Hopper（**H200 `sm_90a`**）与 NVIDIA Blackwell（**B200 / B300 `sm_100f` / `sm_103a`**、**RTX 5090 `sm_120a`**）。

**fish-scales-ops V2** 实现了 **100% `0.3.0` 公共 API 与契约对齐**（59 个 `torch.ops` schema、85 个函数签名、`torch.compile(fullgraph=True)` 与首次调用即可安全进入 CUDA Graph capture），同时彻底移除了 C++ CUDA 扩展与运行时 NVRTC/JIT，通过 **三层 Gate 7 静态 + 动态可达性门禁** 保证全库 **432** 个交付内核**零死核、零被动态遮蔽的冗余基线核**，且 `import fish_scales_ops` 时**零 `cutlass` / `tvm_ffi` 导入**。

---

## 核心特性

- **纯 CuTe-DSL 离线 AOT，零运行时 JIT**：全部 **432** 个帕累托最优 GPU 内核（`167` `sm_90a` + `138` `sm_100f` + `127` `sm_120a`）均以纯 Python **CuTe-DSL** 编写，在纯 CPU 环境（`CUDA_VISIBLE_DEVICES=""`）下通过隔离 `spawn` 进程并行编译，经 **TVM-FFI** 链接为分架构动态库（`libfso_kernels_sm90a.so`、`libfso_kernels_sm100.so` / `libfso_kernels_sm103a.so`、`libfso_kernels_sm120a.so`）并附带原子内容哈希包封签（bundle seal）。
- **纯净秒级导入 & 首次 CUDA Graph 安全**：`import fish_scales_ops` 不导入 `cutlass` 或 `tvm_ffi` 且零 `DeprecationWarning`；首次调用时按卡惰性 `dlopen` + `tvm_ffi.load_module`，核心算子无需预热即可直接入图（H200 12 档入图提速 **`35.5×`**，B300 首次调用仅 **`~0.62 s`** vs `0.3.0` 30–40 秒冷 JIT；SM120 共享专家侧流预捕获说明见下文）。
- **模块化 Base+Arch 继承 & 参数化路由**：分架构分发按 `_ops/{quant,dense,moe,attention,comm,gdn}/{base,sm90,sm100,sm120}.py` 组织并由惰性 `ArchDispatcher` 统一调度，调优阈值外置在经 Schema 校验的 JSON 表（`tuned/{sm90a,sm100,sm120a}.json`）中，与 `.so` 二进制彻底解耦。
- **7 道自动化门禁 & 独立 KDA 对抗式审计**：所有编译产物均直接从 `.o` 内嵌 CUDA ELF 做 `cuobjdump` 审计（`STACK=0, LOCAL=0, REG<=cap`、cubin SHA256 唯一、`sm_90a` SASS stage-release，以及 **三层 Gate 7 静态 + 动态分发可达性，确保零死核与零遮蔽核**），并参照 [NVlabs/kda](https://github.com/NVlabs/kda) 经纯 FP64 参考、OOD 投毒与计时后原地篡改 CUDA Graph replay 全量验证。

---

## 项目架构与文件目录结构

整个仓库严格按**四层单向解耦**组织：**公共契约 API 层（Layer 1）** → **模块化 `_ops` 分发与外置 `tuned/` 策略层（Layer 2）** → **共享 `_core/` 运行时引擎层（Layer 3）** → **离线纯 CPU `kernels/` + `build/` 构建层（Layer 4）**：

```text
.
├── build/                                   # [第 4 层 - 仅构建期] 离线纯 CPU AOT 编译系统与 7 道门禁
│   ├── aot_build.py                         #   隔离 spawn 子进程 CuTe-DSL -> .o/.cubin -> .so 链接器 + SHA256 缓存 + 拷贝 tuned/*.json 到 _lib/
│   ├── gates.py                             #   7 道纯 CPU 自动化 CI 门禁（契约/接口/纯净导入/调优表/AST/ELF与SASS/零死核可达性）
│   ├── manifest.py                          #   汇总 sm_120a 全量 manifest（127 个内核）
│   ├── manifest_{dense,moe,attn,comm}.py    #   按算子族拆分的 sm_120a KernelSpec 与占位张量工厂
│   ├── manifest_sm100.py                    #   B200/B300 sm_100f/sm_103a manifest（138 个内核）
│   └── manifest_sm90.py                     #   H200 sm_90a manifest（167 个内核）
│
├── kernels/                                 # [第 4 层 - 仅构建期] 纯 Python CuTe-DSL GPU 内核源码（运行时严禁导入）
│   ├── common/                              #   跨架构共享数学、epilogue、同步与 SM120 MMA 原语
│   ├── sm90/                                #   H200 sm_90a（167 个内核；与 Blackwell 严格物理隔离）
│   │   ├── common.py                        #     WGMMA / TMA / DSMEM 辅助与 stage-release 原语
│   │   ├── quant.py                         #     1×128 与 128×128 FP8 量化及排序 MoE gather
│   │   ├── dense_gemm.py                    #     TWO_SETS TMA+WGMMA、Swap-AB、簇内 DSMEM Split-K
│   │   ├── moe_glue.py                      #     Router topk、compact/sorted 路由构建、combine
│   │   └── moe_gemm.py                      #     5 族分组 WGMMA（2×1×1 Split-Gate/Up、2-WG SwiGLU、masked）
│   ├── sm100/                               #   B200/B300 sm_100f/sm_103a（138 个内核）
│   │   ├── quant.py                         #     MXFP8/BSFP8 量化与 128×4 原子缩放因子重排
│   │   ├── bs_gemm.py                       #     tcgen05 UMMA Peak GEMM（双缓冲 cp.async sRes）与融合 Quant-Out
│   │   ├── smallm_gemm.py                   #     Swap-AB DSMEM Split-K（s2/s4）与 Persistent 小 M 内核
│   │   ├── epi_math_f32x2.py                #     向量化 f32x2 GELU / bias / BF16 解包 epilogue 数学库
│   │   ├── moe_glue_sm100.py                #     8-CTA DSMEM 聚类路由、slot-tile 构建器、零 SMEM Combine
│   │   ├── moe.py                           #     7-Warp Fused FC1+FC2（224 线程 mSched 重置）、Slot Decode、128×{128,192,256} Prefill（MXFP8 + MXFP4A8）
│   │   ├── gdn.py                           #     流式 GDN Decode（FP32/BF16 状态、4-CTA DSMEM Gated-RMSNorm）与 Warp Conv1D
│   │   └── _vendor/flashinfer_sm100_blockscaled/  # NVIDIA BSD-3-Clause 上游 SM100 基础模板及 TRIM.diff
│   └── sm120/                               #   RTX 5090 sm_120a（127 个内核）
│       ├── quant.py                         #     1×32 / 1×128 / 128×128 量化与 UE8M0 重排
│       ├── dense_{mxfp8,bsfp8,smallm}.py    #     QMMA.SF Hybrid Stream-K、2-CTA/SM m16_rt1 Small-M、单发射 32×64、Split-K 与 BSFP8/BF16 GEMM
│       ├── moe_{glue,grouped}.py            #     零 SMEM reg256 Top-K、8-CTA 聚类路由 + WS 3D-TMA decode/prefill/masked/compact MoE
│       ├── attn_{prefill,paged_prefill,decode_paged}.py  # D=32..256 MXFP8 Flash Attention（展开 Softmax + 尾部 V 清理）
│       └── comm_p2p.py                      #     PCIe Gen5 P2P all_reduce、reduce_scatter、融合 moe_combine_p2p[_rmsnorm]
│
├── python/fish_scales_ops/                  # [第 1-3 层 - 运行时 Python 包] 零 cutlass、零运行时 JIT
│   ├── __init__.py                          #   [第 1 层] 包入口（fso.comm、fso.gdn、fso.moe_shared 惰性加载，零告警纯净导入）
│   ├── dense/, moe/, moe_shared/, attention/, comm/, gdn/  # [第 1 层] 面向用户的高层 Python API 模块
│   ├── compat/, gemm/                       #   [第 1 层] 冻结 0.3.0 兼容层与历史弃用别名
│   ├── _arch.py, _env.py, _build_info.py    #   [第 3 层] SM 架构探测、环境变量开关、构建元信息
│   ├── _core/                               #   [第 3 层] 共享运行时引擎（跨算子族单一事实源）
│   │   ├── device_ctx.py                    #     DeviceContext + 惰性按卡缓存的 ArchDispatcher（稳态查表 ~30 ns）
│   │   ├── loader.py                        #     惰性 dlopen(libcute_dsl_runtime.so) + tvm_ffi.load_module + tuned JSON 内存缓存
│   │   ├── routing.py, config.py            #     公共薄路由器（确定性优先级仲裁、SM Grid 限流、算子大类分流）
│   │   ├── buffers.py, workspace.py         #     CUDA Graph 安全的按卡 scratch 与 Stream-K/MoE 工作区池
│   │   └── fast_divmod.py                   #     宿主侧魔数快速整除辅助
│   ├── _ops/                                #   [第 2 层] 纯 Python torch.library 注册与模块化 Base+Arch 分发
│   │   ├── register.py                      #     59 个 torch.ops schema + 5 个 FakeTensor 注册（支持 fullgraph compile）
│   │   ├── _align.py                        #     TMA 与向量内存对齐保护
│   │   ├── quant/{__init__,base,sm90,sm100,sm120}.py      # QuantBase 模板基类 + 分架构量化发射器
│   │   ├── dense/{__init__,base,sm90,sm100,sm120}.py      # DenseBase 契约基类 + 分架构帕累托路由与发射器
│   │   ├── moe/{__init__,base,sm90,sm100,sm120}.py        # MoEBase 脚手架基类 + 分架构路由/分组 GEMM/Combine
│   │   ├── attention/{__init__,base,sm90,sm100,sm120}.py  # Prefill/Paged/Decode 基类 + SM120 分发与非 SM120 回退
│   │   ├── comm/{__init__,base,sm120}.py                  # CommBase CUDA IPC 封装 + SM120 P2P 集合通信发射器
│   │   └── gdn/{__init__,base,sm100}.py                   # GdnBase 契约基类 + SM100 流式 GDN Decode 与 Conv1D 发射器
│   ├── _lib/                                #   （构建产物，gitignored）编译后的 libfso_kernels_*.so、kernels_meta*.json、tuned_*.json
│   └── include/fso/activation_contract.h    #   自动生成的 C 激活枚举头文件（单源于 spec/quant_contract.py）
│
├── tuned/                                   # [第 2 层 - 策略配置] 经 Schema 校验的离线调优路由表（sm90a/sm100/sm120a.json）
├── spec/                                    # 单源量化/激活契约与调优表 JSON Schema 定义
├── contracts/0.3.0/                         # 冻结 0.3.0 契约快照（59 schemas、85 签名、架构矩阵）与 31 个回归测试
├── tests/                                   # 硬化模块化 Pytest 套件（conftest, utils/, cpu/, gpu/, quant/, dense/, moe/, attention/, comm/）
├── bench/                                   # 冷 L2 MBU & 双时钟 MFU 基准脚本 + README{,_zh}.md + 全平台总表 BENCHMARK_SUMMARY.md
├── tools/                                   # 契约快照工具（snapshot_contract.py）、冻结测试运行器与冷启动基准
└── docs/                                    # H200 终版验收（h4_sm90_report.md）与 KDA 审计报告（hack-audit*.md）
```

### 核心协作机制说明

1. **惰性多架构继承（`ArchDispatcher` + `base.py` / `sm{90,100,120}.py`）**：
   - `_core/device_ctx.py` 提供 **`ArchDispatcher`**，导入时仅注册 `{9: SM90, 10: SM100, 12: SM120}` 不碰 GPU；首次在某张卡上调用时按硬件架构惰性实例化对应子类并按 `device.index` 缓存（稳态 ~30 ns，天然支持异构多卡）。
   - 每个算子族目录下的 `base.py`（`QuantBase`、`DenseBase`、`MoEBase`、`PrefillBase`/`PagedPrefillBase`/`DecodeBase`、`CommBase`、`GdnBase`）统一承接公共校验、显存分配、配置读取和“默认不支持即报错”兜底；`sm{90,100,120}.py` 子类只覆写各自架构特有的核发射与选型逻辑，扩展下一代 GPU 零侵入既有代码。
2. **三级漏斗路由与 JSON 配置解耦（`tuned/` → `_core/routing.py` → `_ops/<family>/sm*.py`）**：
   - 构建期由 `build/aot_build.py` 将 `tuned/{sm90a,sm100,sm120a}.json` 随 `.so` 拷入 `_lib/`，运行期由 `_core/loader.py` 懒加载并常驻内存缓存，调参无需改代码、无需重编 `.so`。
   - `_core/routing.py` 作为公共薄路由器负责跨架构策略优先级（确定性优先于强行路由）、SM 弹性 Grid 限流与算子大类分流；随后各架构子类根据 `(M, N, K)` 落入小 M 访存、中 M 单波或大 M 算力区间，精准选出帕累托前沿上唯一最优的预编译核名，由 `_core/loader.py` 直接取出缓存的 TVM-FFI 函数指针发射执行。

### 各层职责与隔离边界总览

| 目录层级 | 执行阶段 | 核心职责 | 工程隔离约束 |
|---|---|---|---|
| `kernels/` + `build/` | **仅离线构建期**（CPU） | CuTe-DSL 内核编写、隔离 `spawn` 并行 AOT 编译与 7 道门禁 | 运行时严禁导入；`kernels/sm90/` 与 Blackwell 严格物理隔离 |
| `python/fish_scales_ops/_core/` | **运行时** | `ArchDispatcher`、惰性 `dlopen` + TVM-FFI 加载器、图安全缓冲池、薄路由器 | 零 `cutlass` 导入；`tvm_ffi` 仅在首次 GPU 发射时惰性载入 |
| `python/fish_scales_ops/_ops/` | **运行时** | 纯 Python `torch.library` schema + `{base,sm90,sm100,sm120}` 帕累托路由 | 全部 manifest cubin 必须在此可达（Gate 7 强制把关） |
| `python/fish_scales_ops/{dense,moe,attention,comm,gdn,compat}/` | **运行时** | 面向用户的稳定公共接口与 `0.3.0` 向后兼容层 | 严格冻结对齐 `contracts/0.3.0/`（Gate 1–2 强制把关） |
| `tuned/` + `spec/` | **构建 & 运行时** | 声明式路由阈值与单源量化/激活契约 | 由 Gate 4 自动做 Schema 校验，配置与二进制彻底解耦 |
| `tests/` + `contracts/` + `bench/` | **质量与性能验证** | 硬化 FP64/OOD/CUDA Graph 正确性、冷 L2 MBU / 双时钟 MFU 基准与 KDA 回归 | 子进程隔离 `0.3.0` 对照 + 计时后原地篡改 replay 复验 |

---

## 算子全景清点（6 大算子族，共 432 个帕累托最优 AOT 内核）

| 算子族 | 公共 API 入口 | 支持格式与融合能力 | 各架构核数（`sm_90a` / `sm_100f` / `sm_120a`） | 帕累托内核特化谱系 |
|---|---|---|---|---|
| **1. 量化与重排**（`quant`） | `fso.dense.quantize_activation`、`fso.compat.{quantize_1x32*, quantize_1x128*, quantize_128x128*, silu_chunk_mul_quantize*, repack_fp8_*_scales}` | `1×32` MXFP8（UE8M0）、`1×128` 与 `128×128` Block-FP8、融合 SwiGLU 量化、MoE 分组/排序 gather 量化、`128×4` 原子与逐行 scale 重排 | `12` / `17` / `10`（**39**） | 向量化 packed / narrow / wide / grouped / sorted 量化器（`q128×128` 在 5090 快 `4.63×`、B300 快 `9.10×`） |
| **2. Dense 矩阵乘**（`dense`） | `fso.dense.{prepare_weight, linear, linear_quantized, activation_contract, supported, describe}`、`fso.compat.{linear_mxfp8, linear_fp8, linear_qx, linear_bf16}` | `MXFP8`、`Block-FP8`、`BF16`；融合 `bias`、`residual`、`gelu_erf` 及融合输出 MXFP8 量化（`linear_quantized`）；`K==0` 与非对齐残差安全 | `124` / `70` / `61`（**255**） | **sm_90a**：`TWO_SETS` TMA+WGMMA + Swap-AB + DSMEM Split-K；**sm_100f**：`tcgen05` UMMA 单波/CLC Peak + 双缓冲 `cp.async` `sRes` + 1-WG Quant-Out + Swap-AB `s2/s4`；**sm_120a**：`QMMA.SF` Hybrid Stream-K + 单发射 `32×64` + 2-CTA/SM `m16_rt1` Small-M + Split-K + BSFP8/BF16 |
| **3. 分组 MoE**（`moe`、`moe_shared`） | `fso.moe.{prepare_experts, layer, transient_bytes, supported, describe}`、`fso.moe_shared.{prepare_experts, layer, transient_bytes, supported}`、`fso.compat.{moe_router_topk, moe_build_routing*, moe_combine*, linear_*_grouped_*}` | Top-K 路由（`f32`/`bf16`）、compact/sorted/slot-tile 调度、`-1` 填充桶与 EP=2 远端专家跳过、融合 FC1+SwiGLU+Quant、7-Warp 融合 FC1+FC2（`sm_100f`）、融合共享专家（`fso.moe_shared`，`sm_100f`）、融合 FC2+Combine、`MXFP4A8`（`format="mxfp4"`, `sm_100f`）、`FSO_BATCH_INVARIANT=1`（`sm_90a`） | `31` / `44` / `34`（**109**） | **sm_90a**：5 族 WGMMA（`Cluster 2×1×1` Split-Gate/Up、2-WG SwiGLU、masked）；**sm_100f**：8-CTA DSMEM 聚类路由、7-Warp Fused FC1+FC2、Slot Decode、`128×{128,192,256}` Prefill（MXFP8 + MXFP4A8）；**sm_120a**：零 SMEM `reg256` Top-K、8-CTA 聚类路由、WS 3D-TMA decode/prefill/masked/compact |
| **4. MXFP8 Flash Attention**（`attention`） | `fso.attention.{flash_attn_fwd, mxfp8_fwd, mxfp8_paged_prefill_fwd, plan_paged_prefill, mxfp8_decode_paged_fwd, plan_decode_paged, pre_quantize_*, quantize_*}` | `D ∈ {32, 64, 128, 256}`、因果/非因果、大比例 GQA（`Hq/Hkv > 16`）、变长分页 Prefill 与分页 KV Decode（Split-KV）、展开式 Softmax、`0x7F` KV 尾槽 V 清理、`softmax_scale==0.0` 安全；非 `sm_120` 自动 SDPA 回退或明确拒绝 | `0` / `0` / `17`（**17**） | 连续 Prefill（`D=32..256`）、变长分页 Prefill（`D=32..256`）、分页 Decode（`D=32..256`，含 Fat-CTA 与 Split-KV） |
| **5. PCIe Gen5 P2P 通信**（`comm`，惰性） | `fso.comm.{prepare, workspace_bytes, supported, describe, all_reduce, reduce_scatter, moe_experts, moe_combine_reduce}` | 双卡 PCIe Gen5 P2P（同 PHB、兼容 `Exclusive_Process` 与 CUDA Graph）、零原子操作 push/pull、可选融合 `residual + RMSNorm`、融合 `moe_combine + P2P all_reduce`（双卡逐位一致） | `0` / `0` / `5`（**5**） | `p2p_selftest`、`p2p_allreduce[_rmsnorm]`、`moe_combine_p2p[_rmsnorm]` |
| **6. GDN Decode 与 Conv1D**（`gdn`，惰性） | `fso.gdn.{decode, conv1d_update, decode_step, supported}` | 流式 FP32/BF16 GDN Decode（`K=V=128`）、可选融合 Gated-RMSNorm、4-CTA DSMEM Split-V、因果 Conv1D（`W=4`）、`pad_slot_id` 与零拷贝 `z`/`a`/`b` 视图 | `0` / `7` / `0`（**7**） | `sm100_gdn_decode_{fp32,bf16}_{plain,rmsnorm,rmsnorm_c4}`、`sm100_gdn_conv1d_update` |

**AOT 动态库清点**：`libfso_kernels_sm90a.so`（**167** 核）+ `libfso_kernels_sm100.so`（**138** 核；B300 `(10, 3)` 存在专用 `libfso_kernels_sm103a.so` 时自动优先加载）+ `libfso_kernels_sm120a.so`（**127** 核）= **432 个帕累托最优核**（全部 `STACK=0, LOCAL=0`，**0 不可达或被动态遮蔽的死核**）。

### 算子支持矩阵（Operator Support Matrix）

图例：**原生 CuTe AOT** = 单核架构原生 CuTe-DSL AOT 内核；**多核 AOT（Multi-AOT）** = 多阶段 CuTe-DSL AOT 流水线（如量化/路由 + GEMM + Combine 或 Split-K + Reduce）；**PyTorch 兼容路径** = 用于契约对齐的 PyTorch 回退/参考实现；**不支持** = `supported() == False` 或抛出 `NotImplementedError`。

| 算子 / API 入口 | H200 (`sm_90a`) | B200 / B300 (`sm_100f` / `sm_103a`) | RTX 5090 (`sm_120a`) |
|---|---|---|---|
| `fso.dense.linear`（`bsfp8` / `1×128`）与 `fso.compat.linear_fp8` | **原生 CuTe AOT / Multi-AOT**（WGMMA + Swap-AB + DSMEM Split-K；BF16 `x` 自动衔接 `1×128` 量化） | **Multi-AOT**（`prepare_weight(..., format="bsfp8")` 在加载期转为 MXFP8 供 `fso.dense.linear` 使用；`fso.compat.linear_fp8` 执行 `1×128` scale 重排 + `tcgen05` UMMA） | **原生 CuTe AOT / Multi-AOT**（`prepare_weight(..., format="bsfp8")` 在加载期转为 MXFP8 供 `fso.dense.linear` 使用；`fso.compat.linear_fp8` 走 WS-TMA BSFP8 DP 与 Split-K） |
| `fso.dense.linear`（`mxfp8` / `1×32`） | **不支持**（Hopper 无 MXFP8 MMA 指令） | **原生 CuTe AOT / Multi-AOT**（`tcgen05` UMMA Peak / Swap-AB；BF16 `x` 自动衔接 `1×32` 量化） | **原生 CuTe AOT / Multi-AOT**（QMMA.SF DP / Small-M / Split-K） |
| `fso.dense.linear_quantized`（融合 MXFP8 输出） | **不支持** | **原生 CuTe AOT / Multi-AOT**（`sm100_qout_*`；BF16 `x` 自动衔接 `1×32` 量化） | **原生 CuTe AOT / Multi-AOT**（`dense_mxfp8_quant_*` / Split-K 融合量化归约） |
| `fso.compat.linear_bf16` | **Multi-AOT FP8 量化 GEMM**（`quantize_1x128_contract` + `quantize_128x128` + AOT FP8 GEMM；要求 `K % 128 == 0`、`N % 8 == 0`） | **Multi-AOT FP8 量化 GEMM**（`quantize_1x128_packed` + `quantize_128x128` + `repack_fp8_wgt_scales` + AOT FP8 GEMM；要求 `K % 128 == 0`、`N % 16 == 0`） | **原生 CuTe AOT**（`dense_bf16_sm120`） |
| `torch.ops.fish_scales_ops.repack_mxfp8_scales` | **不支持** | **原生 CuTe AOT**（`repack_ue8m0_atom128x4_sm100`，单发射 `128×4` 原子重排） | **原生 CuTe AOT**（`repack_ue8m0_per_row_sm120`） |
| `fso.moe.layer`（`bsfp8` / `mxfp8`） | **Multi-AOT**（仅 `bsfp8`：路由 + gather 量化 + WGMMA 分组 GEMM + combine；不支持 `mxfp8`） | **Multi-AOT**（原生 `mxfp8`，`bsfp8` 在加载期转为 MXFP8：聚类路由 + gather 量化 + 融合 FC1+FC2 / slot / prefill + combine） | **Multi-AOT**（原生 `mxfp8`，`bsfp8` 在加载期转为 MXFP8：聚类路由 + gather 量化 + WS 3D-TMA 分组 GEMM + combine） |
| `fso.moe.layer`（`mxfp4` / MXFP4A8） | **不支持** | **Multi-AOT**（`*_fp4` slot / 融合 FC1+FC2 / prefill） | **不支持** |
| `fso.moe_shared.layer`（融合共享专家） | **不支持** | **Multi-AOT**（将共享专家映射为统一虚拟专家 `E..E+S-1` 融入 SM100 常驻 MoE；支持 `mxfp8` / `mxfp4`） | **不支持** *（注：`fso.compat.moe_block_mxfp8_sm120` 通过侧流并行重叠独立共享专家，预捕获要求见下文）* |
| `fso.attention.flash_attn_fwd` | **PyTorch 兼容路径**（`torch.nn.functional.scaled_dot_product_attention`） | **PyTorch 兼容路径**（`torch.nn.functional.scaled_dot_product_attention`） | **PyTorch 兼容路径**（`torch.nn.functional.scaled_dot_product_attention`） |
| `fso.attention.mxfp8_{fwd,paged_prefill_fwd,decode_paged_fwd}` | **不支持**（报错并提示使用 `flash_attn_fwd`） | **不支持**（报错并提示使用 `flash_attn_fwd`） | **原生 CuTe AOT**（`D ∈ {32, 64, 128, 256}`，连续 Prefill / 分页 Prefill / Split-KV Decode） |
| `fso.comm.*`（双卡 PCIe Gen5 P2P） | **不支持** | **不支持** | **原生 CuTe AOT / Multi-AOT**（`p2p_allreduce[_rmsnorm]`、`moe_combine_p2p[_rmsnorm]`） |
| `fso.gdn.{decode,conv1d_update,decode_step}` | **不支持** | **原生 CuTe AOT / Multi-AOT**（流式 FP32/BF16 GDN + 4-CTA DSMEM Gated-RMSNorm + Conv1D） | **不支持** |

---

## 软件工程管理与可维护性保障体系

1. **契约先行与公共接口冻结（`contracts/0.3.0/` + Gate 1–2）**：59 个 `torch.ops` schema、85 个函数签名、5 个 `FakeTensor` 与冻结 `test_public_surface.py` 在纯 CPU 阶段自动把关，杜绝无意接口破坏。
2. **正交模块化与物理隔离**：运行时按 `(family, arch)` 正交切分并把公共能力收拢到 `_core/`；`kernels/sm90/` 与 Blackwell 代码完全物理隔离，保障 Hopper 线上零回归。
3. **配置驱动替代黑盒硬编码（`tuned/` + `spec/` + Gate 4）**：所有路由阈值外置为经 Schema 校验的 JSON 表；激活枚举单源于 `spec/quant_contract.py` 自动生成 C 头文件。
4. **可复现纯 CPU 离线 AOT（`build/aot_build.py` + Gate 3）**：编译全程 `CUDA_VISIBLE_DEVICES=""`，每个核在隔离 `spawn` 进程内基于 SHA256 内容哈希增量构建；Gate 3 保证 `-W error::DeprecationWarning` 下纯净导入且零 `cutlass`/`tvm_ffi`/CUDA 初始化。
5. **7 道自动化 CI 门禁（`build/gates.py`）**：契约快照（Gate 1）、冻结公共接口（Gate 2）、纯净导入（Gate 3）、调优表 Schema（Gate 4）、宿主路由 AST 检查（Gate 5）、`.o` ELF `cuobjdump` 审计（全部 432 核 `STACK=0, LOCAL=0, REG<=cap` + SHA256 唯一 + `sm_90a` SASS stage-release — Gate 6）以及 **三层 Gate 7 零死核可达性门禁（第 1 层静态 AST 扫描 + 第 2 层动态分发路由扫描 + 第 3 层显式白名单完备性校验）**，彻底杜绝历史废弃核腐化与动态遮蔽核。
6. **独立 KDA 对抗式审计与硬化回归（`tests/` + `docs/hack-audit*.md`）**：参照 [NVlabs/kda](https://github.com/NVlabs/kda) 验证反量化纯 FP64、逐行 `max_row_rel_l2`、`0x7F` KV 尾槽投毒、`softmax_scale==0.0`、`K==0`、非对齐残差与计时后 OOD 篡改 CUDA Graph replay，全部 7 项确认缺陷已修复并沉淀为永久回归用例。

---

## 实测性能亮点

> 一页全平台性能对比总表见 **[bench/BENCHMARK_SUMMARY.md](bench/BENCHMARK_SUMMARY.md)**；完整评测方法论、硬件理论上限、冷拷贝基线与复现命令见 **[bench/README_zh.md](bench/README_zh.md)**（[English](bench/README.md)）。

所有访存型基准均强制在 CUDA Graph 内实行 **冷 L2 权重轮换**（`>= 2×..5×` L2），同步记录实时 SM 频率并做计时后原地篡改 replay 复验：

- **NVIDIA H200 SXM5（`sm_90a`）** — `167` 核，冷拷贝基线 `4.145 TB/s`（[docs/h4_sm90_report.md](docs/h4_sm90_report.md)）：
  - **冷启动**：12 档 Dense 入图 **`0.75 s`** vs `0.3.0` `26.61 s`（**`35.5×`**）；12 档 MoE **`0.90 s`** vs `3.07 s`（**`3.41×`**）。
  - **MoE（全部 9 套官方套件，139 cells）**：**129 / 139 胜（`92.8%`）**，几何均值 `-3.27%`，**9/9 套件全胜**；`fso_30a3 M=64` 达 **`3,978.5 GB/s`（拷贝基线 `96.0%`）**，`M=8192` 达 **`662.4 TF`**（`1.13×`）。
  - **Dense & 量化**：`dense_A/B/C` 中位提速 `-1.94%..-3.51%`（`cubic_4096` **`1,397 TF` / `70.6%` MFU**）；Quant & Glue **`1.04×`**（`moe_topk` 最高 **`1.61×`**）。
- **NVIDIA GeForce RTX 5090（`sm_120a`）** — `127` 核，冷拷贝基线 `1,515–1,524 GB/s`：
  - **Issue #6 双卡 PCIe Gen5 P2P（`fso.comm`）**：融合 `combine + all-reduce` 净增 **`+1.79 µs`**（`M=1`）..**`+6.50 µs`**（`M=64`），相对 `0.3.0` NCCL 快 **`2.45×–3.33×`**，双卡逐位一致、`0` 原子操作，BusBW **`50.1 GB/s`**（硬件上限 `90.2%`）。
  - **Issue #6 Qwen3.5-35B-A3B EP=2 MoE**：**10 / 10 全胜（`1.06×–1.11×` vs `0.3.0`；`1.09×–2.26×` vs `sglang` Triton FP8）**，带宽 **`1,693 GB/s`**（GDDR7 标称 `94.7%`）。
  - **Issue #12 TP2 LLM、Attention 与量化**：`M=32` TP2 全项全胜 **`1.05×–1.21×`**（48L `bf16 x` **`592.6 µs`**，相对 cuBLAS `-38.6%`）；`decode_bf16x_16x2560x4096` **`1.10×`**；MXFP8 Attention **`1.02×–2.80×`**（`decode D=256` `16.82 µs`，`paged_prefill D=128` `371.7 TF`）；`q128×128` **`4.63×`**。
  - **Qwen3.5-35B-A3B TP2/EP2（`sglang 0.5.20` 端到端与 SM120 优化）**：零 SMEM `reg256` Top-K **`1.67–1.76 µs`**（提速 **`2.3×`** 并反超社区 Triton）；低 K 向量化 staging + 2-CTA/SM `m16_rt1` 使 40L TP2 Dense `M=32` 降 **`-314 µs（1.38×）`**（`shared_dn` **`4.79×`**）；真实权重端到端 `sglang 0.5.20` TP2/EP2 在 `B=1..64` 实现 **`1.22×–1.75×`** Decode 加速（`B=1: 2.11 ms / 474 tok/s`，`B=32: 6.73 ms / 4,755 tok/s`，`nsys` GPU 图耗时 **`-95 µs/step`**，启动 `55.6 → 41.2 s`，与优化前 `cos=0.99984` / `8/8` top-1）。
- **NVIDIA B300 SXM6 AC（`sm_103`）** — `138` 核，冷拷贝基线 `6.33–6.69 TB/s`：
  - **冷启动与量化**：首次 `dense.linear` **`617.5 ms`**（仅 `dlopen`）vs `0.3.0` `~30–40 s` 冷 JIT；`q128×128` **`9.10×`**（`107.7 µs` / `1,869 GB/s`）。
  - **Issue #13 MoE（34 负载）**：Family B Uniform **10 / 13 胜**（`M=64` **`6,032 GB/s` = 拷贝基线 `95.3%`**，`M=1280` **`1.09×`**）；Zipf **6 / 7 胜**（最高 **`1.10×`**，**`907.8 TF`**）；`B_ep2 M=1024` **`1.25×`**；`512|1` pad 开销由 `+35.0%` 降至 **`+22.7%`**；原生 `MXFP4A8` 纯 GEMM 达 **`5.88 TB/s`（`92.7%` 拷贝基线）** 与 **`2,982 TF`（`61.6%` 实时 MFU）**。
  - **Issue #12 音频塔与 48 层 LLM**：双缓冲 `cp.async` 零冲突 `sRes` 使 `M=1079` 195 层音频塔再降 `-71 µs` 至 **`1,521.2 µs`（反超 `0.3.0` 至 `1.02×`，相对 cuBLAS `-21.7%`）**；48L LLM `bf16 x` 胜 **`1.01×–1.05×`**（`M=1,16,48,64`），`o M=2048`（`2b`）**`15.85 µs`**（相对 cuBLAS `-28.8%`）。
  - **SM100 GDN（`fso.gdn`）与 Drama 3 全栈端到端（`C=128`）**：流式 `fso.gdn` 在 `B=128` 下 FP32 全步达 **`96.1 µs`**（相对 Triton **`1.15×`**，**`74.7%` Spec / `89.3%` 拷贝基线 MBU**），BF16 全批次 `B=1..128` 领先 **`1.14×–1.38×`**（`B=128` `67.6 µs`）；Drama 3 全栈（`MXFP4A8 MoE + GDN + 4L MXFP8 边界 MoE + selective Dense`）将 `C=128` 稳态步长由 **`15.54` 压至 `9.44–9.47 ms`**（vs `sglang_bsfp8` **`1.64×–1.65×`**，vs `sglang_bf16` **`1.81×`**），E2E 吞吐从 **`4,825` 提至 `6,755–6,834 fps`（`1.40×–1.42×`）**，显存降 **`20.3 GB（-37.8%）`**（保留 BF16 音频塔档位为 **`9.62 ms / 32.35 GB`**）。

---

## 快速开始

### 1. 环境依赖

- **运行时**：Python `>= 3.10`、CUDA `13.0+`、PyTorch `>= 2.11`、`apache-tvm-ffi >= 0.1.11`
- **仅构建期（AOT 编译）**：`nvidia-cutlass-dsl`（运行时完全不导入）+ CUDA Toolkit（Gate 6 需 `cuobjdump`）

### 2. 纯 CPU 离线 AOT 构建与 7 道门禁校验

```bash
# 编译 H200 (sm_90a — 167 个内核)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_90a --jobs 16

# 编译 B200 / B300 (sm_100f — 138 个内核)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_100f --jobs 12

# 编译 RTX 5090 (sm_120a — 127 个内核)
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_120a --jobs 16

# 运行全部 7 道静态、契约、导入、AST、ELF/SASS 与零死核门禁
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

```python
import torch
import fish_scales_ops as fso

# 1. Dense MXFP8 / Block-FP8 线性层与融合量化输出
x = torch.randn(64, 2560, dtype=torch.bfloat16, device="cuda")
w = torch.randn(4096, 2560, dtype=torch.bfloat16, device="cuda")
bias = torch.randn(4096, dtype=torch.bfloat16, device="cuda")
dw = fso.dense.prepare_weight(w, format="mxfp8")  # sm_90 请使用 format="bsfp8"
y = fso.dense.linear(x, dw, bias=bias, activation="gelu_erf")
yq, sy = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")  # sm_100 / sm_120

# 2. 分组 MoE 层
experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")  # sm_90 请使用 format="bsfp8"
topk_ids, topk_w, _ = fso.compat.moe_topk_from_logits(logits, topk=8, renormalize=True)
out = fso.moe.layer(x_moe, experts, topk_ids, topk_w)

# 3. MXFP8 Flash Attention 与双卡 PCIe Gen5 P2P 集合通信 (sm_120a)
q_fp8, q_s = fso.attention.pre_quantize_q(q)
k_fp8, k_s = fso.attention.pre_quantize_k(k)
v_fp8, v_s = fso.attention.pre_quantize_v(v)
attn_out = fso.attention.mxfp8_fwd(q_fp8, q_s, k_fp8, k_s, v_fp8, v_s, causal=True)

comm = fso.comm.prepare(world_size=2, rank=rank, max_tokens=4096, hidden=2048)
comm.connect(peer_handles)  # 双卡交换 [comm0.export_handle(), comm1.export_handle()]
ar_out, res_out = fso.comm.all_reduce(x_ar, comm, residual=res, norm_weight=gamma)

# 4. 流式 GDN Decode 与因果 Conv1D (sm_100f / sm_103a)
gdn_out = fso.gdn.decode_step(
    mixed_qkvz, mixed_ba, conv_state, conv_weight, A_log, dt_bias,
    ssm_states, state_indices, scale=128**-0.5, norm_weight=norm_w, pad_slot_id=-1,
)
```

---

## 合法输入与并发规范

- 全系列 Dense 入口对 `K == 0` 行为保持一致（在零矩阵乘结果上精确执行 epilogue）。
- `quantize_1x32*` 块内 amax 遵循 IEEE `maxNum` 语义：含有限值与 `NaN` 的块在 FP8 输出中保留 `NaN`（`0x7F`）；`±Inf` 饱和至最大有限 FP8（`±448 × 2^127`）。
- 按设备复用的 scratch 缓冲池（`_core/buffers.py`、`_core/workspace.py`）面向单流顺序执行及 CUDA Graph 场景；同卡多流并发调用同一工作区时需由调用方做流间同步。
- 在 `sm_120a` 上，Hybrid Stream-K `linear` 与纯 Data-Parallel `linear_quantized` 可能因 FP32 分块归约顺序存在极小差异（`rel_l2 <= 1.5e-4`）；设置 `FSO_DISABLE_STREAMK=1` 可获得逐位一致的 DP 归约结果。
- **SM120 共享专家 CUDA Graph 预捕获要求**：当 `overlap_shared=True`（默认开启，除非设置 `FSO_MOE_BLOCK_OVERLAP=0`）时，`fso.compat.moe_block_mxfp8_sm120` 会在惰性创建的按卡侧流（`DeviceContext.get_side_stream()`）上并行执行共享专家。由于 CUDA 禁止在已开启的 CUDA Graph 捕获期内新建流，使用 `overlap_shared=True` 的调用方**必须在入图前执行一次 eager 预热调用**（或显式传入 `overlap_shared=False` / 设置 `FSO_MOE_BLOCK_OVERLAP=0`）。

---

## 开源协议

本项目基于 **Apache License 2.0** 协议发布（见根目录 [LICENSE](LICENSE) 与 `python/pyproject.toml`）。`kernels/sm100/_vendor/flashinfer_sm100_blockscaled/` 下的 SM100 基础模板归属 NVIDIA CORPORATION & AFFILIATES 版权所有，遵循上游 **BSD-3-Clause** 协议（完整版权声明与免责条款已收录于根目录 [LICENSE](LICENSE) 并随二进制分发包一并打包）及 `TRIM.diff`。
