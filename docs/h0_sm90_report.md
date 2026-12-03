# fish-scales-ops (V2) · 第二阶段 H200（`sm_90a`）H0 退出报告

| 项 | 内容 |
|---|---|
| 阶段 | H0：契约冻结、0.3.0 H200 基线与 A/A 噪声标定、8 项 `sm_90a` PoC 与 Plan A/B 决策 |
| 状态 | **H0 完成，等待确认后进入 H1（`h200-h1-quant-glue`）** |
| 工作树 / 分支 | `/Users/aniya/agy_fso/fso_v2_wt_h200_h0_poc` · `h200-h0-poc`（切自 `main` `d5bce3c`，未触碰 `perf/sm120-accel` 及任何 `fso_v2_wt_opt_*` 分支） |
| 基线版本 | `fish-scales-ops 0.3.0`（`master` `a2f2334`，NVRTC 13.0 JIT） |
| 测试硬件 / 环境 | `aniya-dev` · 1× NVIDIA H200（`sm_90a`，132 SM，60 MiB L2，143.8 GiB HBM3e，700 W TDP，自然睿频 max 1980 MHz）· `torch 2.13.0+cu130` · `nvidia-cutlass-dsl 4.6.2` · `tvm_ffi 0.1.11` · `sglang 0.5.20` |

---

## 1. 契约冻结与测试基线（§1、§6）

1. **实测 `sm_90` 接口矩阵**：已在 H200 上对 `0.3.0` 运行 74 项探测并冻结至 [`contracts/0.3.0/arch_matrix_sm90.json`](../contracts/0.3.0/arch_matrix_sm90.json)（54 项 `ok`、20 项 `error`），逐条覆盖：
   - 所有 MXFP8 接口（`format="mxfp8"` 的 `prepare_weight`/`prepare_experts`、`quantize_1x32_fp8`、`silu_chunk_mul_quantize_1x32_fp8`、`linear_mxfp8`、5 个 MXFP8 attention 入口）及 Blackwell scale 重排入口（`repack_fp8_act_scales`、`repack_fp8_wgt_scales`、`quantize_1x128_fp8_packed`）在 `sm_90` 上精确抛 `NotImplementedError`（attention 信息含 `flash_attn_fwd`）；
   - `linear_fp8` 收到 `int32` 预打包 scale 抛 `ValueError`；`fso.dense.linear_quantized` 抛 `NotImplementedError`；`linear_qx` 可用；`flash_attn_fwd` 走 torch SDPA。
2. **冻结 10 个 `sm_90` 专属测试**：原样拷贝自 `fish-scales-ops 0.3.0`（`a2f2334`）至 `contracts/0.3.0/tests/`，清单记录于 [`contracts/0.3.0/tests/README.md`](../contracts/0.3.0/tests/README.md)。
3. **本地门禁**：`python3 build/gates.py --allow-missing-cuobjdump` **Gates 1–5 全部 PASS**（Gate 6 待 H1 首次编译 `_lib/kernels_meta.json` 后启用）。

---

## 2. 8 项 `sm_90a` CuTe-DSL + AOT + TVM-FFI PoC 结果（全部 PASS）

PoC 脚本位于 [`tools/poc_sm90.py`](../tools/poc_sm90.py)，完整 CPU 编译审计与 H200 交替 A/B 实测报告位于 [`docs/poc_sm90_cpu_report.json`](poc_sm90_cpu_report.json) 与 [`docs/poc_sm90_gpu_report.json`](poc_sm90_gpu_report.json)。

### 2.1 PoC 1–8 门禁总览

| PoC | 验证目标 | 结论 | 关键证据 |
|---|---|---|---|
| **PoC 1** | Normal dense `bs_gemm_sm90`（持久化 warp-specialized、TMA A/B/sFA + multicast、`setmaxnreg`、full `sD` deferred TMA store） | **PASS** | 32/32 kernel 纯 CPU AOT 编译 `STACK=0, LOCAL=0, UNWAITED=0`；大 M prefill 达到 **98.4–102.2% of 0.3.0**（1113–1177 TF，触达 690–693 W / 700 W 功率墙），全部 `eq=True` |
| **PoC 2** | Swap-AB + Cluster 内 `st.async` DSMEM Split-K（1-WG `C=1..4` & 2-WG `C=4..5`、rank 序确定性归约） | **PASS** | `down_m16` 达 **98.2%**（2.70 TB/s，56.3% MBU）、`wqkv_m16` **97.9%**、`wo_m16` **93.8% (Plan A) / 95.9% (Plan B)**、`conv_out_m117` **91.3%**（GPU kernel 93.5%），`cos=1.000000` |
| **PoC 3** | Plan A（运行时 `N, K`）vs Plan B（编译期 `N, K`）对比（§4.3） | **PASS** | 见 §2.3：Plan A 与 Plan B 差距仅 1.2–2.0%（prefill）与 2.1–3.6%（decode），确定 **Plan A 为主 + host fast-divmod + 必要热点 Plan B 兜底** |
| **PoC 4** | 逐 bit 数值等价（`bs_gemm` == `smallm S=1` == `split-K BI=1` == `0.3.0` 非 split-K） | **PASS** | 7/7 形状（`wo_m1/16/56/64/128`, `wqkv_m16`, `n320_m16`）全部 `bs_eq_smallm_s1=True`、`bs_eq_splitk_bi1=True`、`max_abs=0.0`，所有非 split-K 形状与 `0.3.0` `torch.equal == True` |
| **PoC 5** | 运行期零 `cutlass` 导入 + TMA multicast 正确性 | **PASS** | 子进程封禁 `import cutlass` 下加载 `libpoc_sm90a.so`（2.31 MiB，32 kernels），`POC5_OK multicast_bitwise_eq=True no_cutlass=True` |
| **PoC 6** | `cluster=(1,1,1)` attribute vs 无 cluster attribute | **PASS** | `wo_m16` (`7.12 vs 7.13 us`)、`wqkv_m16` (`6.61 vs 6.54 us`)、`shared_gu_m16` (`4.37 vs 4.36 us`) 差异可忽略（仍按 0.3.0 惯例仅在 `C > 1` 时附带 cluster attr） |
| **PoC 7** | SASS 寄存器 / spill / `SETMAXREG` / `DEPBAR` / stage-release 静态审计 | **PASS** | 32/32 kernel `STACK=0, LOCAL=0, UNWAITED=0`；定位并根治 `ptxas C7508`（`min_blocks_per_mp=1`）与 `ptxas C7514`（chunked unroll 消除跨回边在途 WGMMA） |
| **PoC 8** | 零预热首次直接 CUDA Graph Capture + `cuOccupancyMaxActiveClusters` | **PASS** | `direct_capture_ok=True`（`bs_gemm_rt_c2m` 与 `smallm_splitk_t16_c4` 首次直接入图与 eager `torch.equal == True`）；200 KB SMEM 实测活跃 cluster 表 `{2:66, 3:39, 4:30, 5:22, 6:17, 7:15, 8:15}` 与 0.3.0 完全一致 |

### 2.2 H200 交替 A/B 实测性能（7 轮交替往返 + 实时 SM 频率/功耗采集）

#### Prefill & Mid-M（全部 `eq_030 = True`，100% 逐 bit 等价于 0.3.0）

| 形状 (`M×N×K`) | 0.3.0 (`us` / TF / clkMFU) | v2 Plan A 最佳 (`us` / TF / 相对速度) | v2 Plan B (`us` / TF / 相对速度) | 实测功耗 / 频率 |
|---|---|---|---|---|
| `down_m2048` (`2048×2560×9728`) | `88.59 us` / 1151.4 TF / 72.4% | `128×160 c2m`: **`88.39 us`** / 1154.0 TF (**100.2%**) | **`86.66 us`** / **1177.1 TF** (**102.2%**, clkMFU **75.6%**) | **690 W** @ 1440–1470 MHz（满 TDP 墙） |
| `wo_m2048` (`2048×2560×4096`) | `37.16 us` / 1156.0 TF / 67.2% | `128×160 c2m`: **`37.57–37.78 us`** (**98.3–101.2%**) | **`37.03 us`** / **1159.9 TF** (**100.3%**) | 409–475 W @ 1590–1665 MHz |
| `wqkv_m2048` (`2048×6144×2560`) | `56.31 us` / 1144.1 TF / 65.9% | `256×128 c1×2m`: **`57.25 us`** / 1125.3 TF (**98.4–98.8%**) | **`56.55 us`** / **1139.3 TF** (**99.6%**, clkMFU **66.3%**) | 604 W @ 1590–1605 MHz |
| `gate_up_m2048` (`2048×19456×2560`) | `185.37 us` / 1100.6 TF / 64.6% | `256×128 c1×2m`: **`183.38–187.70 us`** (**98.8–100.1%**, clkMFU **65.7%**) | — | **690 W** @ 1530–1590 MHz（满 TDP 墙） |
| `wo_m512` (`512×2560×4096`) | `12.06 us` / 890.5 TF | `128×80 c1`: **`12.26–12.93 us`** (**93.1–98.3%**) | — | 363–438 W @ 1935–1965 MHz |
| `wqkv_m512` (`512×6144×2560`) | `14.00 us` / 1150.3 TF | `128×192 c1`: **`15.08 us`** (**92.9%**, GPU kernel **95.6%**) | — | 237 W @ 1950 MHz |
| `wo_m128_bs` (`128×2560×4096`) | `7.43 us` / 361.2 TF | `64×48 c1 2set`: **`8.37–8.59 us`** (**86.6–88.8%**, GPU kernel **89.6%**) | — | 403 W @ 1965 MHz |

#### Decode & 2-WG Split-K（全部 `cos = 1.000000`，@ 1980 MHz 满频）

| 形状 (`M×N×K`) | 0.3.0 (`us` / TB/s / MBU) | v2 Plan A 最佳 (`us` / TB/s / MBU / 相对速度) | v2 Plan B / Profiler GPU kernel |
|---|---|---|---|
| `down_m16` (`16×2560×9728`) | `9.14 us` / 2.75 TB/s / 57.3% | `splitk c3 s3`: **`9.31 us`** / **2.70 TB/s** / **56.3%** (**98.2%**) | — |
| `wqkv_m16` (`16×6144×2560`) | `6.37 us` / 2.51 TB/s / 52.2% | `smallm c1 s1`: **`6.50–6.54 us`** / **2.46 TB/s** / **51.2%** (**97.4–97.9%**) | — |
| `wo_m16` (`16×2560×4096`) | `5.36 us` / 1.98 TB/s / 41.3% | `splitk c3 s3`: **`5.72 us`** (**93.8%**) / `c2 s2`: **`5.81 us`** (**92.3%**) | Plan B `k4096`: **`5.59 us` (95.9%)** · GPU kernel `4.67 vs 4.44 us` (**95.1%**) |
| `conv_out_m117` (`117×1280×7680`) | `8.47 us` / 1.31 TB/s / 27.2% | `splitk2 t128 c5 s5`: **`9.27 us`** (**91.3%**) | GPU kernel `8.75 vs 8.18 us` (**93.5%**) |
| `shared_gu_m16` (`16×1024×2048`) | `2.76 us` / 0.78 TB/s / 16.3% | `splitk c4 s4`: **`3.34 us`** (**82.6%**) | GPU kernel `2.91 vs 2.41 us` (**82.8%**, Δ=0.50 us) |

### 2.3 关键微架构实证与 Plan A/B 架构决策（§4.3）

1. **为什么大 M Prefill 在 H200 上已达物理硅极限**：
   - `down_m2048` 与 `gate_up_m2048` 实测功耗已顶在 **690–693 W（700 W TDP 的 99%）**，SM 频率自然压至 1410–1590 MHz，此时我们已达到 **73–76% 时钟归一化 MFU** 并反超 0.3.0（100.1–102.2%）。
   - 系统消融了三种双重叠方案：Warpgroup Ping-Pong（`bar.sync` 排空 TC，-10~15%）、Split-N（`sA` SMEM 读取翻倍，-7~10%）、全宽 2-WG `128×128 TWO_SETS`（在 CuTe-DSL 下以 24/240 寄存器零 spill 编译成功，超越 DeepGEMM v2 的 312 B spill，但因算术强度和 wave 量子化不如 `128×160` / `256×128`，仍慢 5–20%）。结论：**大 M 最优解就是 1-set `128×160 c2m` + `256×128 c1×2m` + SMEM `sSFB` 预载（比直读 L1 快 12–17%）**。
2. **关键 Hopper CuTe-DSL 编译器规则（已验证并将在 H1–H3 复用）**：
   - `setmaxnreg` 必须配 `.launch(..., min_blocks_per_mp=1)` 发射 `.minnctapersm 1`，否则 `ptxas` 触发 `C7508` 静默忽略 `setmaxnreg` 并把寄存器锁在 168 导致 spill；
   - `TWO_SETS` 必须按块展开（chunk-of-4 / chunk-of-8）并在块尾 `wait_group(0)`，禁止 WGMMA 跨循环回边，否则 `ptxas C7514` 串行化全部 WGMMA；
   - `quantize_1x128_fp8` 底层按 `[K//128, m_pad]`（M-fastest）平铺，TMA 零拷贝视图为 `sx.contiguous().view(K // 128, m_pad).T`；
   - `SmallMSwapABSplitK` 将 `SW/SX` 全局加载先发到寄存器、发完 K-block 0 WGMMA 后再落 SMEM + `bar.sync`，并去除尾端 `cp_async_bulk_wait_group(0)`。
3. **Plan A vs Plan B 决策**：
   - **主路径采用 Plan A（运行时 `N, K`）**，并在 H2 正式算子中合入 `torch.profiler` 定位的 4 项零成本优化（把 `tma_partition` 下沉到 producer warp、`CLUSTER_SIZE==1` 关闭 multicast signaling、host 预计算 fast-divmod 消除 tile 调度除法、编译期展开 `S == CLUSTER_C` 的 DSMEM 归约、`NUM_STAGES<=4` 用 `K_CHUNK=4` 避免 `R2UR` 膨胀），预计即可将短 kernel 的 `0.23–0.65 us` 固定尾差完全收平、让 Plan A 逼近 Plan B 的 100–102%；
   - 若 H2 全表实测中仍有极少数热点形状（如 `K=4096/9728`）落后 0.3.0 超过噪声带，再按需增补极少量 Plan B 特化。

---

## 3. 0.3.0 H200 完整基线与 A/A 噪声标定（§1.4、§8）

### 3.1 冷启动基线（[`docs/h0_cold_start_030.json`](h0_cold_start_030.json)）
- **单形状首次冷启动 NVRTC JIT**：Dense **873–1653 ms**（热态 `0.18–0.59 ms`），MoE **1434–1923 ms**（热态 `0.32–0.69 ms`）。
- **12 个 serving bucket 预热 + CUDA Graph Capture**：Dense **26.61 s**（总进程壁钟 28.57 s），MoE **3.07 s**（总进程壁钟 5.28 s）。
- v2 改为 AOT 后冷启动 JIT 为 **0 ms**，且 PoC 8 已验证首次直接入图成功。

### 3.2 Issue #12 ASR Dense 基线
- **Classes（110/110 cell）**：[`docs/h0_issue12_030_classes.jsonl`](h0_issue12_030_classes.jsonl) — `gemm_eq_dense_linear=110/110`、`sm90_gemm_eq_chain=110/110`，`bf16 / fso_gemm` 中位加速 **1.50×**（1.08×–1.83×）。
- **Roles（122/122 cell，含融合 bias / erf-GELU / residual）**：[`docs/h0_issue12_030_roles.jsonl`](h0_issue12_030_roles.jsonl) — `epi_2b_eq_epi=122/122`，`bf16 / fso_epi` 中位加速 **1.29×**（0.82×–1.60×），融合 epilogue 相对未融合最高加速 **1.92×**。

### 3.3 13 个 `fso` Step 三轮 A/A 噪声标定（[`docs/h0_aa_noise_h200.txt`](h0_aa_noise_h200.txt)）
基于同一台 H200、同一份 lock（`~/fso-locks/aniya-dev-h200.lock.json`）、同一 commit `a2f2334` 完成 3 轮全量运行：`perf1`（2026-11-19）、`h0_030_pass2`（2026-12-02）、`h0_030_pass3`（2026-12-02 同日背靠背，每轮 13/13 step 0 错误）：

| 类别 | 包含 Step | 家族中位漂移（3 对两两 diff） | 单 Cell 波动范围 | 建议 H200 验收噪声门禁（§8.2） |
|---|---|---|---|---|
| **MoE 全部 9 步** | `fso_30a3`, `fso_35a3`, `fso_35a3_shared`, `srv_skew_*`, `srv_padded_*`, `srv_ep2_*` | **-0.07% ~ +0.13%** | 绝大多数 **±0.5%** 内；偶发功率限制尖峰 **-2.6% ~ +2.1%**（每表 0–2 cell 超 ±1%） | 家族中位数 **≤ +0.3%**；单 cell decode/padded/ep2 **±1.0%**、大 M 功率受限 prefill **±2.0%**（超界需交替 A/B 复核） |
| **Dense 全部 4 步** | `dense_A`, `mlp_fwd`, `dense_B`, `dense_C` | **-0.07% ~ +0.10%**（decode `-0.06%..+0.09%`，prefill `-0.14%..+0.16%`） | Decode 多在 **±1.5%** 内；大 M prefill（`M≥2048` 700 W 降频区）单轮独立跑可达 **±5–11.5%** | 家族中位数 **≤ +0.5%**；任何大 M dense 单 cell 差异在 **±3–5%** 内不得单轮下结论，必须用 **≥7 轮交替 A/B** 裁决 |

---

## 4. 下一步：H1（`h200-h1-quant-glue`）准备就绪

请确认是否按上述 H0 结论（Plan A 为主 + host fast-divmod + 必要热点 Plan B 兜底 + 实测 H200 噪声门禁）放行进入 **H1（分支 `h200-h1-quant-glue`）**：
1. 补齐 `sm_90a` 量化与 MoE 辅助算子（`quantize_1x128_fp8` 双下限 `1e-10f` / `0x2EDC0000` 与 padding 语义、`quantize_128x128_fp8` 含末行、`quantize_moe_weights_1x128_fp8_sm90`、gather-quantize、SwiGLU-requantize）；
2. 将与 5090 共用的 glue（`moe_router_topk`、`moe_topk_from_logits`、`moe_build_routing`、`moe_combine`）补编 `sm_90a` AOT 产物，打通 `build/aot_build.py` 的 `sm_90a` 构建与 Gate 6；
3. 在 H200 上逐 bit 跑通 `test_fp8_quantization.py`、`test_public_surface.py` 及 `arch_matrix_sm90.json` 对应条目。
