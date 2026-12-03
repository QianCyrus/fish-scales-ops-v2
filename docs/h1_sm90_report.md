# fish-scales-ops (V2) · 第二阶段 H200（`sm_90a`）H1 退出报告

| 项 | 内容 |
|---|---|
| 阶段 | H1：多架构构建/加载/路由基础设施 + `kernels/sm90/` 隔离量化与 MoE 胶水算子（19 个 AOT kernel） |
| 状态 | **H1 完成（6/6 门禁 PASS、8/8 实机验证 PASS、42/42 量化与 combine 逐 bit 一致、50-cell A/B 几何均值 1.040× 快于 0.3.0）** |
| 工作树 / 分支 | `/Users/aniya/agy_fso/fso_v2_wt_h200_h0_poc` · `h200-h1-quant-glue`（切自 `h200-h0-poc` `0637797`） |
| 基线版本 | `fish-scales-ops 0.3.0`（`master` `a2f2334`） |
| 测试硬件 / 环境 | `aniya-dev` · 1× NVIDIA H200（`sm_90a`，132 SM，60 MiB L2，143.8 GiB HBM3e）· `torch 2.13.0+cu130` · `nvidia-cutlass-dsl 4.6.2` · `tvm_ffi 0.1.11` |

---

## 1. 架构隔离与多架构基础设施

按“不同架构目录隔离、运行时按 GPU 自动路由”的设计，H1 完成了全部 H200 基础骨架且未修改 `kernels/sm120/` 与 `kernels/common/` 的任何代码：

- **独立算子目录 `kernels/sm90/`**：零导入 `kernels/sm120/` 或 `kernels/common/`，零 `from __future__ import annotations`：
  - [`kernels/sm90/common.py`](../kernels/sm90/common.py)：Hopper 合法 PTX 原语（精确 IEEE `div/mul/add/fma.rn.f32`、`ex2.approx.ftz.f32`、`cvt.rn.bf16x2.f32`、`cvt.rn.satfinite.e4m3x2.f32`、`tanh.approx.bf16x2` SwiGLU、16B/8B `ld.global.nc`/`st.global`、宽 8/16/32 warp shuffle、PDL、`fast_divmod_u32`）。
  - [`kernels/sm90/quant.py`](../kernels/sm90/quant.py)：8 个 `sm_90a` 量化 kernel（`quantize_1x128_lanes_sm90`、`quantize_1x128_fallback_sm90`、`quantize_128x128_sm90`、`quantize_1x128_grouped_gather_sm90`、`silu_chunk_mul_quantize_1x128_grouped_sm90`、`quantize_1x128_sorted_gather_pair_sm90`、`quantize_1x128_sorted_gather_token_sm90`、`silu_chunk_mul_quantize_1x128_sorted_sm90`）。
  - [`kernels/sm90/moe_glue.py`](../kernels/sm90/moe_glue.py)：11 个 `sm_90a` MoE 胶水 kernel（`moe_topk_from_logits_{u16,f32}_{reg128,reg256,}_sm90`、`moe_build_routing{,_multi}_sm90`、`moe_build_sorted{,_private}_sm90`、`moe_combine_sm90`）。
- **多架构 AOT 构建与加载**：
  - [`build/aot_build.py`](../build/aot_build.py) 支持 `--arch sm_90a|sm_120a`，纯 CPU（`CUDA_VISIBLE_DEVICES=""`）4.30 s 编译生成 616.6 KiB `libfso_kernels_sm90a.so` 与 `kernels_meta_sm90a.json`。
  - [`build/manifest_sm90.py`](../build/manifest_sm90.py) 注册全部 19 个 H1 kernel；[`build/gates.py`](../build/gates.py) 对多架构 tuning table 与全部已构建 cubin 执行 Gates 1–6 检查。
  - [`python/fish_scales_ops/_core/loader.py`](../python/fish_scales_ops/_core/loader.py) 与 [`routing.py`](../python/fish_scales_ops/_core/routing.py) 按 `ctx.sm_major == 9` 自动懒加载 `sm_90a` 产物与 [`tuned/sm90a.json`](../tuned/sm90a.json)。
  - [`python/fish_scales_ops/_core/fast_divmod.py`](../python/fish_scales_ops/_core/fast_divmod.py) 提供精确 Granlund-Montgomery 无符号 32 位除法参数预计算，彻底消除 CuTe-DSL 64 位软除（`CALL.REL.NOINC`）。

---

## 2. 构建门禁与 H200 实机正确性验证

1. **6/6 构建门禁全部 PASS**（`CUDA_VISIBLE_DEVICES="" python3 build/gates.py`）：19/19 `sm_90a` cubin 全部 `STACK=0, LOCAL=0, REG<=cap`（主路径 quant 32–33 regs，topk reg128 32 regs，sort_private 32 regs，combine 60/96 regs）。
2. **8/8 实机验证全部 PASS**（[`tools/verify_h1_sm90.py`](../tools/verify_h1_sm90.py)）：
   - `[H1.1]` 冻结 `test_public_surface.py`（全部 `sm_90` 专属拒绝项）：PASS。
   - `[H1.2]` 冻结 `test_fp8_quantization.py`（函数 1–5，含 128×128 末行 amax、`1e-10f` vs `0x2EDC0000` 下限与 padding 规则）：PASS。
   - `[H1.3]` 冻结 `test_moe_router_topk.py`（全部 8 组 `E=64..1024` + CUDA Graph replay）：PASS。
   - `[H1.4]` 冻结 `test_moe_sorted_sm90.py`（全部 21 组含 `E=1024, M=8192, masked="all"` + sorted gather 逐 bit 等价 + Graph replay）：PASS。
   - `[H1.5]` `quantize_moe_weights_1x128_fp8_sm90`、`moe_build_routing`（单/多 CTA + Graph）、4 个 MoE gather/SwiGLU 量化、`moe_combine`/`moe_combine_sorted`（`topk=1..12`）、`jit_compiler_sm90`、零拷贝 `prepare_experts`、全部 `sm_90` 拒绝路径：PASS。
   - `[H1.6]` 冻结 `test_misaligned_x.py` H1 子集（offset 2..14、pitch `[2,1001]`/`[2,1002]`、非连续、全部拒绝均 **0 CUDA events**）：PASS。
   - `[H1.7]` 子进程封禁 `import cutlass` + **零预热首次直接 CUDA Graph Capture** 完整 H1 算子链：PASS。
   - `[H1.8]` 与 `fish-scales-ops 0.3.0` 实机逐 bit 交叉比对：
     - **42/42 量化与 combine 输出张量 100% 逐 bit 相同（`diff=0`）**；
     - **`silu_s` 与 `silu_g` 均 `q_bit_exact=True (0 diff)`、`s_bit_exact=True (max_s_diff=0.0)`**；
     - **`moe_topk_from_logits` 的 `ids` 100% 逐 bit 相同，`max |dw| = 5.960e-08`**。

---

## 3. H200 交替 A/B 微基准（vs `0.3.0`，50 个 H1 Cell）

完整原始数据见 [`docs/h1_ab_bench_sm90.json`](h1_ab_bench_sm90.json)（[`tools/bench_h1_ab_sm90.py`](../tools/bench_h1_ab_sm90.py)，3 轮 ABBA 冷 L2 CUDA Graph 计时）：

- **50 个 H1 cell 几何平均加速比：`1.040×`**（较首版未优化 `0.880×` 提升 `+18.2%`）。
- 关键优化来源：`fast_divmod_u32` 消除 64 位软除分支、32-warp（1024 线程）4 路寄存器缓存私有直方图 `moe_build_sorted_private_sm90`、`reg128`/`reg256` 寄存器常驻 + lane-0 外提 `moe_topk`、128 线程双 4-wide `LDG.128` 突发 `moe_combine_sm90`、`sorted_gather_pair` 掩盖 `flat_to_sorted` 访存延迟、以及 2-step 配对 `sorted_gather_token`。

| 算子家族 | 相对 `0.3.0` 速度区间 | 典型代表（`0.3.0` → `v2`） |
|---|---|---|
| `moe_topk_from_logits` | **`1.224× – 1.613×`** | `M=4096, E=128`: `11.14 → 6.90 us` (`1.613×`)；`M=1, E=128`: `3.33 → 2.46 us` (`1.350×`) |
| `silu_chunk_mul_quantize_1x128_sorted` | **`1.036× – 1.212×`** | `M=1`: `1.70 → 1.40 us` (`1.212×`)；`M=4096`: `45.62 → 38.26 us` (`1.192×`) |
| `moe_build_sorted` | **`0.981× – 1.063×`** | `M=1024`: `5.98 → 5.64 us` (`1.061×`)；`M=4096`: `12.98 → 12.21 us` (`1.063×`) |
| `quantize_1x128_sorted_gather` | **`0.956× – 1.050×`** | `M=16`: `1.57 → 1.51 us` (`1.044×`)；`M=4096`: `33.52 → 31.91 us` (`1.050×`) |
| `quantize_1x128` / `contract` | **`0.957× – 1.002×`** | `M=4096, K=9216`: `31.91 → 31.86 us` (`1.002×`)；小 M 差值仅 `0.02–0.08 us` |
| `moe_combine` / `+bias` | **`0.948× – 0.989×`** | `M=1024+bias`: `12.35 → 12.49 us` (`0.989×`)；小 M 差值仅 `0.09–0.12 us` |
