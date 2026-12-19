# fish-scales-ops (V2)

[English](README.md) | [简体中文](README_zh.md) | [基准评测与指标说明](bench/README_zh.md) | [全平台性能对比总表](bench/BENCHMARK_SUMMARY.md)

**fish-scales-ops V2**（`0.4.0`）为 Hopper（H200）、Blackwell 数据中心 GPU（B200 / B300）和 RTX 5090 提供 CuTe-DSL 算子。Python 包保留了 [0.3.0 契约](contracts/0.3.0/)中的 59 个 `torch.ops` schema 和 85 个函数签名。

---

## 核心特性

- **离线编译**。CuTe-DSL 内核在 CPU 上编译。Python 通过 `torch.library` 注册算子，首次调用时加载对应架构的 TVM-FFI 动态库。导入 `fish_scales_ops` 时不会加载 `cutlass` 或 `tvm_ffi`。
- **按架构分发**。各算子族结合设备能力、张量形状与[调优表](tuned/)选择内核。核心算子支持 CUDA Graph 捕获。使用 SM120 共享专家侧流时，捕获前需先预热，详见下文。
- **验证**。七项 CPU 检查覆盖公共契约、导入行为、路由、二进制资源和分发可达性。GPU 测试覆盖数值结果与 CUDA Graph 回放。

**升级已有安装时**，请用与 Python 包相同的源码版本重新构建所有部署目标。SM120 兼容性和多架构构建步骤见[快速开始](#快速开始)，各内核的适用条件见[分架构选型](#分架构选型)。

---

## 项目架构与文件目录结构

整个仓库严格按**四层单向解耦**组织：**公共契约 API 层（Layer 1）** → **模块化 `_ops` 分发与外置 `tuned/` 策略层（Layer 2）** → **共享 `_core/` 运行时引擎层（Layer 3）** → **离线纯 CPU `kernels/` + `build/` 构建层（Layer 4）**：

```text
.
├── build/                                   # [第 4 层 - 仅构建期] 离线纯 CPU AOT 编译系统与 7 道门禁
│   ├── aot_build.py                         #   隔离 spawn 子进程 CuTe-DSL -> .o/.cubin -> .so 链接器 + SHA256 缓存 + 拷贝 tuned/*.json 到 _lib/
│   ├── gates.py                             #   7 道纯 CPU 自动化 CI 门禁（契约/接口/纯净导入/调优表/AST/ELF与SASS/零死核可达性）
│   ├── manifest.py                          #   汇总 sm_120a 全量 manifest（155 个内核）
│   ├── manifest_{dense,moe,attn,comm}.py    #   按算子族拆分的 sm_120a KernelSpec 与占位张量工厂
│   ├── manifest_sm100.py                    #   B200/B300 sm_100f/sm_103a manifest（180 个内核）
│   └── manifest_sm90.py                     #   H200 sm_90a manifest（168 个内核）
│
├── kernels/                                 # [第 4 层 - 仅构建期] 纯 Python CuTe-DSL GPU 内核源码（运行时严禁导入）
│   ├── common/                              #   跨架构共享数学、epilogue、同步与 SM120 MMA 原语
│   ├── sm90/                                #   H200 sm_90a（168 个内核；模块化家族入口与子模块，与 Blackwell 物理隔离）
│   │   ├── common.py                        #     WGMMA / TMA / DSMEM 辅助与 stage-release 原语
│   │   ├── quant.py                         #     1×128（含融合 RMSNorm+Quant）与 128×128 FP8 量化及排序 MoE gather
│   │   ├── dense_gemm.py                    #     TWO_SETS TMA+WGMMA、Swap-AB、簇内 DSMEM Split-K
│   │   ├── moe_glue.py                      #     Router topk、compact/sorted 路由构建、combine
│   │   └── moe_gemm.py                      #     5 族分组 WGMMA（2×1×1 Split-Gate/Up、2-WG SwiGLU、masked）
│   ├── sm100/                               #   B200/B300 sm_100f/sm_103a（180 个内核；模块化家族入口与子模块）
│   │   ├── quant.py                         #     MXFP8/BSFP8 量化与 128×4 原子缩放因子重排
│   │   ├── bs_gemm.py                       #     tcgen05 UMMA Peak GEMM（双缓冲 cp.async sRes）与融合 Quant-Out
│   │   ├── smallm_gemm.py                   #     Swap-AB DSMEM Split-K（s2/s4）与 Persistent 小 M 内核
│   │   ├── epi_math_f32x2.py                #     向量化 f32x2 GELU / bias / BF16 解包 epilogue 数学库
│   │   ├── moe_glue_sm100.py                #     8-CTA DSMEM 聚类路由、slot-tile 构建器、零 SMEM Combine
│   │   ├── moe.py                           #     7-Warp Fused FC1+FC2（224 线程 mSched 重置）、Slot Decode、128×{128,192,256} Prefill（MXFP8 + MXFP4A8）
│   │   ├── gdn.py                           #     流式 GDN Decode（FP32/BF16 状态、4-CTA DSMEM Gated-RMSNorm）与 Warp Conv1D
│   │   └── _vendor/flashinfer_sm100_blockscaled/  # NVIDIA BSD-3-Clause 上游 SM100 基础模板及 TRIM.diff
│   └── sm120/                               #   RTX 5090 sm_120a（155 个内核；模块化家族入口与子模块）
│       ├── quant.py                         #     1×32 / 1×128 / 128×128 量化与 UE8M0 重排
│       ├── dense_{mxfp8,bsfp8,smallm}.py    #     QMMA.SF Hybrid Stream-K、2-CTA/SM m16_rt1 Small-M、单发射 32×64、Split-K 与 BSFP8/BF16 GEMM
│       ├── moe_{glue,grouped}.py            #     零 SMEM reg256 Top-K、8-CTA 聚类路由 + WS 3D-TMA decode/prefill/masked/compact MoE
│       ├── attn_{prefill,paged_prefill,decode_paged}.py  # D=32..256 MXFP8 Flash Attention（展开 Softmax + 尾部 V 清理）
│       └── comm_p2p.py                      #     PCIe Gen5 P2P all_reduce、reduce_scatter、融合 moe_combine_p2p[_rmsnorm]
│
├── python/fish_scales_ops/                  # [第 1-3 层 - 运行时 Python 包] 零 cutlass、零运行时 JIT
│   ├── __init__.py                          #   [第 1 层] 包入口（fso.comm、fso.gdn、fso.moe_shared 惰性加载，零告警纯净导入）
│   ├── quant/, dense/, moe/, moe_shared/, attention/, comm/, gdn/  # [第 1 层] 面向用户的高层 Python API 模块
│   ├── compat/, gemm/                       #   [第 1 层] 冻结 0.3.0 兼容层与历史弃用别名
│   ├── _arch.py, _env.py, _build_info.py    #   [第 3 层] SM 架构探测、环境变量开关、构建元信息
│   ├── _core/                               #   [第 3 层] 共享运行时引擎（跨算子族单一事实源）
│   │   ├── device_ctx.py                    #     DeviceContext + 惰性按卡缓存的 ArchDispatcher
│   │   ├── loader.py                        #     惰性 dlopen(libcute_dsl_runtime.so) + tvm_ffi.load_module + tuned JSON 内存缓存
│   │   ├── routing.py, config.py            #     公共薄路由器（确定性优先级仲裁、SM Grid 限流、算子大类分流）
│   │   ├── buffers.py, workspace.py         #     CUDA Graph 安全的按卡 scratch 与 Stream-K/MoE 工作区池
│   │   └── fast_divmod.py                   #     宿主侧魔数快速整除辅助
│   ├── _ops/                                #   [第 2 层] 纯 Python torch.library 注册与模块化 Base+Arch 分发
│   │   ├── register.py                      #     59 个 torch.ops schema + 5 个 FakeTensor 注册（支持 fullgraph compile）
│   │   ├── _align.py                        #     TMA 与向量内存对齐保护
│   │   ├── quant/{__init__,base,sm90,sm100,sm120}.py      # QuantBase 模板基类 + 分架构量化发射器
│   │   ├── dense/{__init__,base,sm90,sm100,sm120}.py      # DenseBase 契约基类 + 分架构选型与发射器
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
   - `_core/device_ctx.py` 提供 **`ArchDispatcher`**，导入时仅注册 `{9: SM90, 10: SM100, 12: SM120}` 不碰 GPU；首次在某张卡上调用时按硬件架构惰性实例化对应子类并按 `device.index` 缓存。
   - 每个算子族目录下的 `base.py`（`QuantBase`、`DenseBase`、`MoEBase`、`PrefillBase`/`PagedPrefillBase`/`DecodeBase`、`CommBase`、`GdnBase`）统一承接公共校验、显存分配、配置读取和“默认不支持即报错”兜底；`sm{90,100,120}.py` 子类只覆写各自架构特有的核发射与选型逻辑，扩展下一代 GPU 零侵入既有代码。
2. **三级漏斗路由与 JSON 配置解耦（`tuned/` → `_core/routing.py` → `_ops/<family>/sm*.py`）**：
   - 构建期由 `build/aot_build.py` 将 `tuned/{sm90a,sm100,sm120a}.json` 随 `.so` 拷入 `_lib/`，运行期由 `_core/loader.py` 懒加载并常驻内存缓存，源码目录中的表优先于打包副本。发布调参结果时重新运行完整构建，更新元数据及校验值。
   - `_core/routing.py` 作为公共薄路由器负责跨架构策略优先级（确定性优先于强行路由）、SM 弹性 Grid 限流与算子大类分流；随后各架构子类根据 `(M, N, K)` 落入小 M 访存、中 M 单波或大 M 算力区间，选出对应的预编译内核，由 `_core/loader.py` 直接取出缓存的 TVM-FFI 函数指针发射执行。

### 各层职责与隔离边界总览

| 目录层级 | 执行阶段 | 核心职责 | 工程隔离约束 |
|---|---|---|---|
| `kernels/` + `build/` | **仅离线构建期**（CPU） | CuTe-DSL 内核编写、隔离 `spawn` 并行 AOT 编译与 7 道门禁 | 运行时严禁导入；`kernels/sm90/` 与 Blackwell 严格物理隔离 |
| `python/fish_scales_ops/_core/` | **运行时** | `ArchDispatcher`、惰性 `dlopen` + TVM-FFI 加载器、图安全缓冲池、薄路由器 | 零 `cutlass` 导入；`tvm_ffi` 仅在首次 GPU 发射时惰性载入 |
| `python/fish_scales_ops/_ops/` | **运行时** | 纯 Python `torch.library` schema + `{base,sm90,sm100,sm120}` 选型 | Gate 7 要求动态覆盖清单中的每个内核，或明确说明保留原因 |
| `python/fish_scales_ops/{dense,moe,attention,comm,gdn,compat}/` | **运行时** | 面向用户的稳定公共接口与 `0.3.0` 向后兼容层 | 严格冻结对齐 `contracts/0.3.0/`（Gate 1–2 强制把关） |
| `tuned/` + `spec/` | **构建 & 运行时** | 声明式路由阈值与单源量化/激活契约 | 由 Gate 4 自动做 Schema 校验，配置与二进制彻底解耦 |
| `tests/` + `contracts/` + `bench/` | **质量与性能验证** | 硬化 FP64/OOD/CUDA Graph 正确性、冷 L2 MBU / 双时钟 MFU 基准与 KDA 回归 | 子进程隔离 `0.3.0` 对照 + 计时后原地篡改 replay 复验 |

---

## 算子全景清点（6 大算子族，共 502 个 AOT 内核）

| 算子族 | 公共 API 入口 | 支持格式与融合能力 | 各架构核数（`sm_90a` / `sm_100f` / `sm_120a`） | 内核特化 |
|---|---|---|---|---|
| **1. 量化与重排**（`quant`） | `fso.dense.quantize_activation`、`fso.compat.{quantize_1x32*, quantize_1x128*, quantize_128x128*, silu_chunk_mul_quantize*, repack_fp8_*_scales}` | `1×32` MXFP8（UE8M0）、`1×128` 与 `128×128` Block-FP8、融合 SwiGLU 量化、MoE 分组/排序 gather 量化、`128×4` 原子与逐行 scale 重排 | `12` / `18` / `10`（**40**） | 向量化 packed / narrow / wide / grouped / sorted 量化器 |
| **2. Dense 矩阵乘**（`dense`） | `fso.dense.{prepare_weight, linear, linear_quantized, activation_contract, supported, describe}`、`fso.compat.{linear_mxfp8, linear_fp8, linear_qx, linear_bf16}` | `MXFP4A8`、`MXFP8`、`Block-FP8`、`BF16`；融合 `bias`、`residual`、`gelu_erf` 及融合输出 MXFP8 量化（`linear_quantized`）；`K==0` 与非对齐残差安全 | `124` / `111` / `76`（**311**） | **sm_90a**：`TWO_SETS` TMA+WGMMA + Swap-AB + DSMEM Split-K；**sm_100f**：`tcgen05` UMMA 单波/CLC Peak + 双缓冲 `cp.async` `sRes` + 1-WG Quant-Out + Swap-AB `s2/s4`；**sm_120a**：`QMMA.SF` Hybrid Stream-K + 单发射 `32×64` + 2-CTA/SM `m16_rt1` Small-M + Split-K + BSFP8/BF16 |
| **3. 分组 MoE**（`moe`、`moe_shared`） | `fso.moe.{prepare_experts, layer, transient_bytes, supported, describe}`、`fso.moe_shared.{prepare_experts, layer, transient_bytes, supported}`、`fso.compat.{moe_router_topk, moe_build_routing*, moe_combine*, linear_*_grouped_*}` | Top-K 路由（`f32`/`bf16`）、compact/sorted/slot-tile 调度、`-1` 填充桶与 EP=2 远端专家跳过、融合 FC1+SwiGLU+Quant、7-Warp 融合 FC1+FC2（`sm_100f`）、融合共享专家（`fso.moe_shared`，`sm_100f` / `sm_103a`）、融合 FC2+Combine、`MXFP4A8`（`format="mxfp4"`, `sm_100f` / `sm_120a`）、`FSO_BATCH_INVARIANT=1`（`sm_90a`） | `31` / `44` / `47`（**122**） | **sm_90a**：5 族 WGMMA（`Cluster 2×1×1` Split-Gate/Up、2-WG SwiGLU、masked）；**sm_100f**：8-CTA DSMEM 聚类路由、7-Warp Fused FC1+FC2、Slot Decode、`128×{128,192,256}` Prefill（MXFP8 + MXFP4A8）；**sm_120a**：零 SMEM `reg256` Top-K、8-CTA 聚类路由、WS 3D-TMA decode/prefill/masked/compact |
| **4. MXFP8 Flash Attention**（`attention`） | `fso.attention.{flash_attn_fwd, mxfp8_fwd, mxfp8_paged_prefill_fwd, plan_paged_prefill, mxfp8_decode_paged_fwd, plan_decode_paged, pre_quantize_*, quantize_*}` | `D ∈ {32, 64, 128, 256}`、因果/非因果、大比例 GQA（`Hq/Hkv > 16`）、变长分页 Prefill 与分页 KV Decode（Split-KV）、展开式 Softmax、`0x7F` KV 尾槽 V 清理、`softmax_scale==0.0` 安全；非 `sm_120` 自动 SDPA 回退或明确拒绝 | `0` / `0` / `17`（**17**） | 连续 Prefill（`D=32..256`）、变长分页 Prefill（`D=32..256`）、分页 Decode（`D=32..256`，含 Fat-CTA 与 Split-KV） |
| **5. PCIe Gen5 P2P 通信**（`comm`，惰性） | `fso.comm.{prepare, workspace_bytes, supported, describe, all_reduce, reduce_scatter, moe_experts, moe_combine_reduce}` | 双卡 PCIe Gen5 P2P（同 PHB、兼容 `Exclusive_Process` 与 CUDA Graph）、零原子操作 push/pull、可选融合 `residual + RMSNorm`、融合 `moe_combine + P2P all_reduce`（双卡逐位一致） | `0` / `0` / `5`（**5**） | `p2p_selftest`、`p2p_allreduce[_rmsnorm]`、`moe_combine_p2p[_rmsnorm]` |
| **6. GDN Decode 与 Conv1D**（`gdn`，惰性） | `fso.gdn.{decode, conv1d_update, decode_step, supported}` | 流式 FP32/BF16 GDN Decode（`K=V=128`）、可选融合 Gated-RMSNorm、4-CTA DSMEM Split-V、因果 Conv1D（`W=4`）、`pad_slot_id` 与零拷贝 `z`/`a`/`b` 视图 | `0` / `7` / `0`（**7**） | `sm100_gdn_decode_{fp32,bf16}_{plain,rmsnorm,rmsnorm_c4}`、`sm100_gdn_conv1d_update` |

三份清单共定义 **502 个内核**（Hopper 167 个、Blackwell 数据中心 GPU 180 个、RTX 5090 155 个）。可选的 `sm_103a` 构建与 `sm_100f` 共用[同一份 180 项清单](build/manifest_sm100.py)，只计一次。

### 算子支持矩阵（Operator Support Matrix）

图例：**原生 CuTe AOT** = 单核架构原生 CuTe-DSL AOT 内核；**多核 AOT（Multi-AOT）** = 多阶段 CuTe-DSL AOT 流水线（如量化/路由 + GEMM + Combine 或 Split-K + Reduce）；**PyTorch 兼容路径** = 用于契约对齐的 PyTorch 回退/参考实现；**不支持** = `supported() == False` 或抛出 `NotImplementedError`。

| 算子 / API 入口 | H200 (`sm_90a`) | B200 / B300 (`sm_100f` / `sm_103a`) | RTX 5090 (`sm_120a`) |
|---|---|---|---|
| `fso.dense.linear`（`bsfp8` / `1×128`）与 `fso.compat.linear_fp8` | **原生 CuTe AOT / Multi-AOT**（WGMMA + Swap-AB + DSMEM Split-K；BF16 `x` 自动衔接 `1×128` 量化） | **Multi-AOT**（`prepare_weight(..., format="bsfp8")` 在加载期转为 MXFP8 供 `fso.dense.linear` 使用；`fso.compat.linear_fp8` 执行 `1×128` scale 重排 + `tcgen05` UMMA） | **原生 CuTe AOT / Multi-AOT**（`prepare_weight(..., format="bsfp8")` 在加载期转为 MXFP8 供 `fso.dense.linear` 使用；`fso.compat.linear_fp8` 走 WS-TMA BSFP8 DP 与 Split-K） |
| `fso.dense.linear`（`mxfp8` / `1×32`） | **不支持**（Hopper 无 MXFP8 MMA 指令） | **原生 CuTe AOT / Multi-AOT**（`tcgen05` UMMA Peak / Swap-AB；BF16 `x` 自动衔接 `1×32` 量化） | **原生 CuTe AOT / Multi-AOT**（QMMA.SF DP / Small-M / Split-K） |
| `fso.dense.linear`（`mxfp4` / MXFP4A8） | **不支持** | **原生 CuTe AOT**（TMA 解包，`tcgen05`） | **原生 CuTe AOT**（混合精度块缩放 MMA） |
| `fso.dense.linear_quantized`（融合 MXFP8 输出） | **不支持** | **原生 CuTe AOT / Multi-AOT**（`sm100_qout_*`；BF16 `x` 自动衔接 `1×32` 量化） | **原生 CuTe AOT / Multi-AOT**（`dense_mxfp8_quant_*` / Split-K 融合量化归约） |
| `fso.compat.linear_bf16` | **Multi-AOT FP8 量化 GEMM**（`quantize_1x128_contract` + `quantize_128x128` + AOT FP8 GEMM；要求 `K % 128 == 0`、`N % 8 == 0`） | **Multi-AOT FP8 量化 GEMM**（`quantize_1x128_packed` + `quantize_128x128` + `repack_fp8_wgt_scales` + AOT FP8 GEMM；要求 `K % 128 == 0`、`N % 16 == 0`） | **原生 CuTe AOT**（`dense_bf16_sm120`） |
| `torch.ops.fish_scales_ops.repack_mxfp8_scales` | **不支持** | **原生 CuTe AOT**（`repack_ue8m0_atom128x4_sm100`，单发射 `128×4` 原子重排） | **原生 CuTe AOT**（`repack_ue8m0_per_row_sm120`） |
| `fso.moe.layer`（`bsfp8` / `mxfp8`） | **Multi-AOT**（仅 `bsfp8`：路由 + gather 量化 + WGMMA 分组 GEMM + combine；不支持 `mxfp8`） | **Multi-AOT**（原生 `mxfp8`，`bsfp8` 在加载期转为 MXFP8：聚类路由 + gather 量化 + 融合 FC1+FC2 / slot / prefill + combine） | **Multi-AOT**（原生 `mxfp8`，`bsfp8` 在加载期转为 MXFP8：聚类路由 + gather 量化 + WS 3D-TMA 分组 GEMM + combine） |
| `fso.moe.layer`（`mxfp4` / MXFP4A8） | **不支持** | **Multi-AOT**（`*_fp4` slot / 融合 FC1+FC2 / prefill） | **Multi-AOT**（分组 MXFP4A8、SwiGLU、FC2 后加权归约） |
| `fso.moe_shared.layer`（融合共享专家） | **不支持** | **Multi-AOT**（将共享专家映射为统一虚拟专家 `E..E+S-1` 融入 SM100 常驻 MoE；路由专家与共享专家须同为 `mxfp8` 或同为 `mxfp4`） | **不支持** *（注：`fso.compat.moe_block_mxfp8_sm120` 通过侧流并行重叠独立共享专家，预捕获要求见下文）* |
| `fso.attention.flash_attn_fwd` | **PyTorch 兼容路径**（`torch.nn.functional.scaled_dot_product_attention`） | **PyTorch 兼容路径**（`torch.nn.functional.scaled_dot_product_attention`） | **PyTorch 兼容路径**（`torch.nn.functional.scaled_dot_product_attention`） |
| `fso.attention.mxfp8_{fwd,paged_prefill_fwd,decode_paged_fwd}` | **不支持**（报错并提示使用 `flash_attn_fwd`） | **不支持**（报错并提示使用 `flash_attn_fwd`） | **原生 CuTe AOT**（`D ∈ {32, 64, 128, 256}`，连续 Prefill / 分页 Prefill / Split-KV Decode） |
| `fso.comm.*`（双卡 PCIe Gen5 P2P） | **不支持** | **不支持** | **原生 CuTe AOT / Multi-AOT**（`p2p_allreduce[_rmsnorm]`、`moe_combine_p2p[_rmsnorm]`） |
| `fso.gdn.{decode,conv1d_update,decode_step}` | **不支持** | **原生 CuTe AOT / Multi-AOT**（流式 FP32/BF16 GDN + 4-CTA DSMEM Gated-RMSNorm + Conv1D） | **不支持** |

---

## 软件工程管理与可维护性保障体系

1. **契约先行与公共接口冻结（`contracts/0.3.0/` + Gate 1–2）**：59 个 `torch.ops` schema、85 个函数签名、5 个 `FakeTensor` 与冻结 `test_public_surface.py` 在纯 CPU 阶段自动把关，杜绝无意接口破坏。
2. **正交模块化与物理隔离**：运行时按 `(family, arch)` 正交切分并把公共能力收拢到 `_core/`；`kernels/sm90/` 与 Blackwell 代码完全物理隔离。
3. **配置驱动替代黑盒硬编码（`tuned/` + `spec/` + Gate 4）**：所有路由阈值外置为经 Schema 校验的 JSON 表；激活枚举单源于 `spec/quant_contract.py` 自动生成 C 头文件。
4. **可复现纯 CPU 离线 AOT（`build/aot_build.py` + Gate 3）**：编译全程 `CUDA_VISIBLE_DEVICES=""`，每个核在隔离 `spawn` 进程内基于 SHA256 内容哈希增量构建；Gate 3 保证 `-W error::DeprecationWarning` 下纯净导入且零 `cutlass`/`tvm_ffi`/CUDA 初始化。
5. **7 道自动化 CI 门禁（`build/gates.py`）**：契约快照（Gate 1）、冻结公共接口（Gate 2）、纯净导入（Gate 3）、调优表 Schema（Gate 4）、宿主路由 AST 检查（Gate 5）、`.o` ELF `cuobjdump` 审计（检查各构建目标的 `STACK=0, LOCAL=0, REG<=cap` + SHA256 唯一 + `sm_90a` SASS stage-release — Gate 6）以及 **三层 Gate 7 零死核可达性门禁（第 1 层静态 AST 扫描 + 第 2 层动态分发路由扫描 + 第 3 层显式白名单完备性校验）**。
6. **独立 KDA 对抗式审计与硬化回归（`tests/` + `docs/hack-audit*.md`）**：参照 [NVlabs/kda](https://github.com/NVlabs/kda) 验证反量化纯 FP64、逐行 `max_row_rel_l2`、`0x7F` KV 尾槽投毒、`softmax_scale==0.0`、`K==0`、非对齐残差与计时后 OOD 篡改 CUDA Graph replay，全部 7 项确认缺陷已修复并沉淀为永久回归用例。

---

## 分架构选型

以下路径均沿用原有接口。`M` 表示展平前导维度后的行数。

- **H200 · BSFP8 矩阵乘**。部分两路和三路 Split-K 内核只在需要复用流水线槽位时才发出释放信号。其中，两路内核在分片恰好包含两个长度为 128 的 K 块时，将缩放因子保存在寄存器中，累加顺序保持不变。其他长度的分片走通用循环。[Split-K 回归测试](tests/dense/test_sm90_splitk.py)覆盖不等长分片、输出尾块和修改缩放因子后的图回放。
- **B200 / B300 · 融合 SiLU 与 MXFP8 量化**。对于形状为 `[..., 2 * I]` 的 BF16 gate/up 输入（`I` 是 128 的正整数倍），当 `1 ≤ M ≤ 24`、缓冲区按 16 字节对齐且打包缩放因子少于 `2³¹` 个 32 位字时，`fso.compat.silu_chunk_mul_quantize_1x32_fp8` 默认使用 8×128 分块。处理有效行的线程块同时将打包的 UE8M0 填充区清零。其余合法输入沿用 wide 或 narrow 内核。[sm100.json](tuned/sm100.json) 中的 `host_family_select.silu_1x32_decode_max_m` 默认值为 `24`。
- **RTX 5090 · MXFP8 矩阵乘**。`fso.compat.linear_mxfp8` 复用发射计划，缓存不持有用户张量或流。输入已量化、输出为 BF16 且无融合操作时，若 `33 ≤ M ≤ 63` 且合并后可省去第二波线程块，选型器会将两个 `32×64` 块合为一个 `64×64` 块。BF16 输入、融合偏置、残差或激活、量化输出以及 SM121 沿用原有分块策略。详见[分波边界测试](tests/cpu/test_sm120_dense_one_wave.py)。

### 性能对比

[基准总表](bench/BENCHMARK_SUMMARY.md)和 [Hopper 报告](docs/h4_sm90_report.md)记录的是早期构建。请按照[基准指南](bench/README_zh.md)在同一张卡上用相同形状复测当前构建，分开报告 eager 调用与 CUDA Graph 回放延迟。算子平均值可能掩盖个别形状的回退。`0.3.0` 没有原生 MXFP4 共享专家的等价实现，此项请单列延迟或比较两个 V2 构建。

---

## 快速开始

### 1. 环境依赖

- [包依赖](python/pyproject.toml)包括 Python `>=3.10`、PyTorch `>=2.11` 和 `apache-tvm-ffi>=0.1.11`。请使用支持 CUDA 的 PyTorch。
- 从源码构建时，建议使用已验证的 Python 3.12 环境，并确保 `PATH` 中有用于链接的 `gcc`。编译和验证还需要 CUDA Toolkit（含 `ptxas` 和 `cuobjdump`）、`nvidia-cutlass-dsl`、`setuptools>=77.0.3`、`wheel` 和 `pytest`。已验证环境使用 CUDA 13.0、PyTorch `2.13.0+cu130`、`nvidia-cutlass-dsl==4.8.1` 和 `apache-tvm-ffi==0.1.16`。

### 2. 离线构建与验证 AOT 动态库

> **升级 SM120 时请注意**，Python 发射代码与已编译的 MXFP8 包装函数同步变更。成套的旧库和旧元数据即使能通过自身校验，也可能与新版 Python 包不兼容。请完整构建目标架构，随 Python 包一起部署整个 `_lib/` 目录，包括 `libfso_kernels_sm120a.so`、`kernels_meta.json` 和 `tuned_sm120a.json`。单独构建 `--family dense` 不会更新主库。升级后请重启已加载旧包的进程。

在干净的源码目录中按需选择构建命令，多个目标依次执行。B300 优先加载专用的 `sm_103a` 构建，找不到时使用 `sm_100f`。B200 需要 `sm_100f`。若同时分发两者，请一并重建。

```bash
# H200
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_90a --jobs 12
# B200 / B300
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_100f --jobs 12
# RTX 5090
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_120a --jobs 12
# B300 专用构建（可选）
CUDA_VISIBLE_DEVICES="" python3 build/aot_build.py --arch sm_103a --jobs 12

CUDA_VISIBLE_DEVICES="" python3 build/gates.py
```

### 3. 安装与回归测试

在仓库根目录执行以下命令。GPU 用例分别验证 H200 的 Split-K 舍入与回放、B200 / B300 的打包输出字节、RTX 5090 的缩放因子布局与 CUDA Graph 回放。pytest 会跳过其他架构的用例。

```bash
python3 -m pip install --no-build-isolation -e ./python
python3 -c "import fish_scales_ops as fso; print(fso.build_info())"
CUDA_VISIBLE_DEVICES="" python3 -m pytest -q tests/cpu/

python3 -m pytest -q -ra tests/dense/test_sm90_splitk.py \
    tests/gpu/test_sm100_silu_decode_bytes.py \
    tests/dense/test_sm120_mxfp8_eager_gpu.py
```

完整正确性套件使用 `python3 -m pytest tests/ -m "not perf"`。若需差分测试，请将 `FSO_030_PATH` 指向另行构建的 `0.3.0` 源码树中的 `python/` 目录。性能基准使用 `python3 -m pytest -m perf -v -s` 单独运行。

---

## 使用示例

```python
import torch
import fish_scales_ops as fso

# 1. Dense MXFP8 / Block-FP8 线性层与融合量化输出
x = torch.randn(64, 2560, dtype=torch.bfloat16, device="cuda")
w = torch.randn(4096, 2560, dtype=torch.bfloat16, device="cuda")
bias = torch.randn(4096, dtype=torch.bfloat16, device="cuda")
fmt = "mxfp8" if fso.dense.supported("mxfp8") else "bsfp8"
dw = fso.dense.prepare_weight(w, format=fmt)
torch.cuda.current_stream().synchronize()  # 在服务启动前等待权重准备完成，只需执行一次
y = fso.dense.linear(x, dw, bias=bias, activation="gelu_erf")
if fmt == "mxfp8":
    yq, sy = fso.dense.linear_quantized(x, dw, bias=bias, activation="gelu_erf")
```

启用 PDL（Programmatic Dependent Launch）后，MXFP8 GEMM 可能提前预取权重。请在首次调用前完成权重和缩放因子的写入，之后保持只读。调用 `fso.compat.linear_mxfp8` 时，输入、权重及其缩放因子须按 16 字节对齐，并保留 `fso.compat.quantize_1x32_fp8` 返回的打包缩放因子布局。

下面的片段需要使用模型中的张量，通信示例还需两个通信进程。请按硬件选择相应片段。

```python
# 2. Blackwell 上使用 BF16 专家权重的分组 MoE
# Hopper 需传入 FP8 权重，指定 format="bsfp8" 并提供 FP32 分块缩放因子 sw13 和 sw2
experts = fso.moe.prepare_experts(w13, w2, format="mxfp8")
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

[双 RTX 5090 的实验性 `MoeEP2` 接口](bench/README_zh.md#moe-p2p-5090) 在前向中组合 PCIe AllGather 和 FSO ReduceScatter。单独编译动态库后，可显式传给 `MoeEP2`，或在基准中选择 `fso-p2p`。所有设备的默认通信路径保持不变。

---

### B300 与 RTX 5090 上的 MXFP4A8（W4A8）

`format="mxfp4"` 使用打包的 E2M1 权重和 MXFP8 激活。BF16 输入在运行时量化。`prepare_weight` 和 `prepare_experts` 保留检查点中的权重与缩放值，仅按架构重排。请先完整构建目标架构的 AOT 库，捕获 CUDA Graph 前在相同形状下预热一次。

- 权重和缩放均用 CUDA `uint8` 张量。每字节的低 4 位对应偶数列，高 4 位对应奇数列。沿 K 每 32 个元素共享一个 UE8M0 缩放字节 `b`，表示 `2**(b - 127)`。加载时拒绝 `255`。
- Dense 的 `w` 为 `[N,K/2]`，`sw` 为 `[N,K/32]`，`K` 必须是 128 的正整数倍。`linear` 可直接输出 12352 列。`linear_quantized` 要求 `N` 是 128 的倍数，可在加载前将权重和缩放补零至 12416 行。
- MoE 的 `w13` 按 gate、up 两段排列，形状为 `[E,2I,H/2]`，`w2` 为 `[E,H,I/2]`。`sw13` 和 `sw2` 形状分别为 `[E,2I,H/32]` 和 `[E,H,I/32]`。`H` 和 `I` 均须是 128 的正整数倍。路由权重在 FC2 后应用，`-1` 表示跳过该槽。融合共享专家 `fso.moe_shared` 仅支持 SM100/103。在这些 GPU 上，无论使用 MXFP4 还是 MXFP8，`fso.moe_shared.layer` 都会跳过 `[0, E)` 之外的 `int32` 和 `int64` 编号，E 仅计路由专家。

```python
import fish_scales_ops as fso

dw = fso.dense.prepare_weight(w, format="mxfp4", scale=sw)
y = fso.dense.linear(x_bf16, dw, bias=bias)
xq, sx = fso.dense.quantize_activation(x_bf16)
y_prequant = fso.dense.linear(xq, dw, x_scale=sx, bias=bias)
if dw.out_features % 128 == 0:
    yq, sy = fso.dense.linear_quantized(xq, dw, x_scale=sx)

ex = fso.moe.prepare_experts(w13, w2, format="mxfp4", sw13=sw13, sw2=sw2)
out = fso.moe.layer(hidden_bf16, ex, topk_ids, topk_w)
```

在对应 GPU 上运行字节布局、数值及图回放测试。

```bash
PYTHONPATH=python:. python -m pytest -q tests/cpu/test_dense_mxfp4_checkpoint.py \
    tests/gpu/test_dense_mxfp4a8_sm100.py tests/gpu/test_moe_mxfp4_min_scale_sm100.py \
    tests/gpu/test_moe_mxfp4a8.py tests/gpu/test_sm120_mxfp4a8.py
```

可单独运行 SM100/103 共享专家测试和可选的 [#15 路由 MoE 双流压力测试](tests/gpu/test_moe_mxfp4_issue15.py)。多流复用同一工作区时需[显式同步](#合法输入与并发规范)。

在 SM100/103 上，MXFP8 和 MXFP4A8 的融合专家内核仅向已运行的线程块分配 FC1 任务。使用 CUDA 绿色上下文前请重新构建 SM100 AOT 库。32 SM 回归测试在设有超时的子进程中执行。

```bash
PYTHONPATH=python:. python -m pytest -q tests/cpu/test_moe_shared_ids.py tests/gpu/test_moe_shared_sm100.py
PYTHONPATH=python:. python -m pytest -q tests/gpu/test_sm100_moe_green.py
FSO_MXFP4_STRESS=1 PYTHONPATH=python:. python -m pytest -q tests/gpu/test_moe_mxfp4_issue15.py
```

## 合法输入与并发规范

- 全系列 Dense 入口对 `K == 0` 行为保持一致（在零矩阵乘结果上精确执行 epilogue）。
- `quantize_1x32*` 块内 amax 遵循 IEEE `maxNum` 语义：含有限值与 `NaN` 的块在 FP8 输出中保留 `NaN`（`0x7F`）；`±Inf` 饱和至最大有限 FP8（`±448 × 2^127`）。
- 按设备复用的 scratch 缓冲池（`_core/buffers.py`、`_core/workspace.py`）面向单流顺序执行及 CUDA Graph 场景；同卡多流并发调用同一工作区时需由调用方做流间同步。
- 在 `sm_120a` 上，不同的 K 分片可能改变 FP32 归约顺序。启动 Python 前设置 `FSO_DISABLE_STREAMK=1` 可关闭 Stream-K。预量化 MXFP8 的单波分块选择仍然生效。
- **SM120 共享专家 CUDA Graph 预捕获要求**：当 `overlap_shared=True`（默认开启，除非设置 `FSO_MOE_BLOCK_OVERLAP=0`）时，`fso.compat.moe_block_mxfp8_sm120` 会在惰性创建的按卡侧流（`DeviceContext.get_side_stream()`）上并行执行共享专家。由于 CUDA 禁止在已开启的 CUDA Graph 捕获期内新建流，使用 `overlap_shared=True` 的调用方**必须在入图前执行一次 eager 预热调用**（或显式传入 `overlap_shared=False` / 设置 `FSO_MOE_BLOCK_OVERLAP=0`）。

---

## 开源协议

本项目基于 **Apache License 2.0** 协议发布（见根目录 [LICENSE](LICENSE) 与 `python/pyproject.toml`）。`kernels/sm100/_vendor/flashinfer_sm100_blockscaled/` 下的 SM100 基础模板归属 NVIDIA CORPORATION & AFFILIATES 版权所有，遵循上游 **BSD-3-Clause** 协议（完整版权声明与免责条款已收录于根目录 [LICENSE](LICENSE) 并随二进制分发包一并打包）及 `TRIM.diff`。
