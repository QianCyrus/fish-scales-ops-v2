# REVERT_NOTES：恢复 sm120 小 M 的 PDL 重叠（分支 `opt/revert-sm120-pdl`）

## 0. 交接（新负责人先看这里）

分支 `opt/revert-sm120-pdl`（worktree `~/fso-work/opt_revert_sm120`），基于 main `bdc58b3`。只在本地提交，**没有推送，没有合入 main**。

**提交（从旧到新）与审核状态**

| 提交 | 内容 | 审核 |
|---|---|---|
| `7e55023` | 回退本身：smallm 8 个 kernel 恢复 wait 前权重预取 + wait 后触发；DP 16x64 / 16x128 / 32x64 / 64x64、SiLU 量化、`moe_combine` 恢复 wait 后触发；bsfp8 16x64 规则加 `k_blocks <= 32`（R1） | T5RV 审核 **APPROVED**（`~/fso-work/opt/reviews/T5RV_review_20261211T0436Z/REVIEW.md`，审的是 e763f94 为止） |
| `e763f94` | 去掉 `quantize_1x32_grouped_gather` 的触发（官方表上它让一格比 main 慢）；改正 `moe_combine` 的过时注释 | 同上，**APPROVED** |
| `4afbd7c` | 本文件第一版 | 同上 |
| `4d53455` | op 自己拷贝了 W / SW（W 不连续、SW 不规范）时，smallm 以 pdl = 0 启动；新增测试；35 处触发点和权重产出 kernel 处写明不变量 | T5FU 审核 **NOT APPROVED**（`~/fso-work/opt/reviews/T5FU_review_20261211T0537Z/REVIEW.md`）：唯一阻塞是 `compat.linear_mxfp8` 自己先拷贝 W，op 看不到 → 已在 a922d88 修 |
| `a922d88` | `compat.linear_mxfp8` 不再自己拷贝 W；测试补 compat 和 bf16x 退回 raw 的用例；注释补全权重 kernel 名单；说明残余风险 | T5FU2 审核 **NOT APPROVED，只因文档**（`~/fso-work/opt/reviews/T5FU2_review_20261211T0559Z/REVIEW.md`）：代码、测试、.so 都确认过。文档项已在最后的文档提交里改（§3：用户选 (a) 及各选项代价、raw API docstring、对照组说明、`dense_smallm.py` 名单） |
| `1ffa72f` | D2'（用户批准）：fso 自己的 MoE layer 链里 grouped GEMM 传 pdl = 2，在 wait 前读 `masked_m` / `blk0`；raw grouped 入口不变；新增 launch 顺序测试；raw / compat 入口 docstring 写明前提（用户决定 (a)）；中间 kernel 触发处的不变量注释 | **未审核** |
| `956b6da` | 修 D2' 测试里 compact 布局 routing kernel 的名字（只改测试） | **未审核** |
| `b51d746` | D2' 补全：重新打开 `quantize_1x32_grouped_gather` 的提前触发（wait 之后），也就是原型 pFM2 的顺序。只有 1ffa72f 时 layer 格子只回来一半，见 §6 | **未审核** |
| 本文件所在的提交（文档，紧跟 `b51d746`） | 本文件的 D2' 一节、交接一节、(a) 决定的文档项 | **未审核** |

- kernel 二进制（逐个 cubin 核对过）：
  - `e763f94`–`956b6da`：`libfso_kernels_sm120a.so` 是 `9498a445…`，这些提交只改 host 代码、测试和注释；
  - `b51d746` 重新打开 gather 的触发后，.so 回到 `de8cac6d…`，与 7e55023 逐字节相同。
- 下文 RV = 7e55023，RV2 = e763f94，RV3 = 4d53455，RV4 = a922d88，RV5 = 1ffa72f（D2' 第一版），RV6 = b51d746（分支头）。

**原始数据在哪里**
- 本分支的验证数据：`runs/perf/t5_revert/`，不进 git，按仓库惯例。主要有：
  - `official/`：每一遍 run_perf 原样拷回的目录，以及 `commands.txt`；
  - `rv/`、`rv2/`、`rv3/`、`rv4/`、`rv5/`、`rv6/`：各提交的 parity、bitcheck、测试 xml、race_check、nvidia-smi 快照、命令记录（rv5 = 1ffa72f / 956b6da，rv6 = b51d746）；
  - `prewait/`：v1.2 扫描、`hand_prewait_slice.py`、`d2_sass_check.py` 及其输出、负对照；
  - `make_revert_tables.py`：生成本文件所有表格；
  - `revert_tables/`：生成的各张表。
- T5 的归因与规格：`~/fso-work/opt/specs/T5-5090-regression.md`；原始测量在 `~/fso-work/opt/specs/T5_measure/`（`revert/` 有本分支脚本和表格的副本）；进度记录在 `~/fso-work/opt/specs/T5.PROGRESS.md`。
- 5090 pod 上的工作目录：`~/fso-work/t5/`，含各臂的树 `v_*` 和各 chain 的原始输出。

**还剩什么没做**
1. D2'（`1ffa72f`、`956b6da`、`b51d746`）和最后的文档提交需要一轮新的独立审核。
2. 合入：本分支没有推送、没有合入 main。S4 合入时须遵守两点：
   - sm120 白名单不能包含权重产出 kernel（§3）；
   - 64x128 DP 和 split-K reduce 的触发在官方表上会变慢（§5 第 3 条）。
3. 按范围有意不做、留给以后的：
   - raw grouped 入口（官方 MoE 表的 `fso_mxfp8_grouped` 行）不恢复；
   - split-K fp32 部分和的格子（wo / gdn_out / down，M = 96–256）；
   - mlp_fwd M = 160 / 192 / 256 未拆分归因；
   - Stream-K 大 M；
   - bb8a72c 时就落后 0.3.0 的格子（§5）。

## 说明

- 背景与归因：`~/fso-work/opt/specs/T5-5090-regression.md`（T5 规格），原始数据 `~/fso-work/opt/specs/T5_measure/`。本分支的验证数据在 `runs/perf/t5_revert/`（不进 git，按仓库惯例）：构建日志、门禁日志、pre-wait 扫描、parity、bitcheck、官方 run_perf 的每一遍原样拷回的目录，以及生成下面表格的脚本 `runs/perf/t5_revert/make_revert_tables.py`。
- 所有 GPU 测量都在 5090 pod 的卡 1（A1:00.0，UUID GPU-bc5c3881…），每条命令单独一次 `~/bin/gpulock … --gpus 1`；官方 harness 用 `--lock runs/perf/t5_revert/official/5090_gpu1_t5.lock.json`（`bench/env/5090.lock.json` 的拷贝，只换了卡和锁文件；默认 lock 永远落在 C1，不能用 `--gpus 1` 包它）。

## 1. 改了什么

| 文件 | 改动 | 恢复的是 |
|---|---|---|
| `kernels/sm120/dense_smallm.py`（8 个小 M kernel：bf16x / prequant × m8_rt1 / m8 / m16_rt1 / m64） | 权重 ring 预取（只读 W 与 SW，前 ≤ 8 步，K ≤ 2048 时就是第一个 tile group 的全部权重）挪回 `griddepcontrol.wait` **之前**；wait 之后立刻 `griddepcontrol.launch_dependents` | bb8a72c / 0.3.0 `smallm_tc.cuh` 的顺序 |
| `kernels/sm120/dense_mxfp8.py` | DP tile 16x64 / 16x128 / 32x64 / 64x64（bf16 与 quant 输出各 4 个）在 wait 之后立刻触发 | bb8a72c 的 `release_at_start=1` |
| `kernels/sm120/quant.py` | `silu_chunk_mul_quantize_1x32`、`silu_chunk_mul_quantize_1x32_grouped`、`quantize_1x32_grouped_gather` 在 wait 之后立刻触发。gather 的触发经历了三步：7e55023 恢复；e763f94 去掉，因为没有 D2' 时它让一格比 main 慢（§4.3 变体表）；b51d746 在 D2' 之后重新打开（§6） | bb8a72c |
| `kernels/sm120/moe_glue.py` | `moe_combine`（含 small 版）在 wait 之后立刻触发 | bb8a72c |
| `python/fish_scales_ops/_ops/dense/sm120.py`（RV3） | `linear_mxfp8_raw` / `linear_mxfp8_bf16x` 如果为这次调用拷贝了 W（不连续）或 SW（布局不规范），这次 smallm launch 传 pdl = 0（§3） | 新增（审核建议 1） |
| `python/fish_scales_ops/gemm/mxfp8.py`（RV4） | 公开 API `compat.linear_mxfp8`（= `gemm.mxfp8.linear_mxfp8`）不再自己执行 `w_fp8.contiguous()`，把 W 原样交给 op，由 backend 拷贝并据此设 pdl = 0；sm100 backend 也会自己拷贝不连续的 W（`_ops/dense/sm100.py` 的 `w_c`） | 第二轮审核的阻塞项 |
| `tests/dense/test_sm120_weight_copy_pdl.py`（RV3，RV4 扩充） | 强制走各条拷贝路径（raw op、bf16x op、bf16x 退回 raw、`compat.linear_mxfp8`；W 不连续或 SW 不规范），PDL 开，eager + graph 重放，与不拷贝的结果逐位比较，并记录 smallm 实际收到的 pdl 和 kernel 家族 | 新增 |
| `python/fish_scales_ops/_ops/moe/prewait.py`（新）、`_ops/moe/sm120.py`、`gemm/mxfp8.py`（RV5） | D2'：fso 自己的 MoE layer 链里 grouped GEMM 传 pdl = 2（wait 前读 `masked_m` / `blk0` 并预取专家权重）；raw grouped 入口不变（§6） | bb8a72c 的 grouped 顺序，范围收窄到 layer 链 |
| `tests/moe/test_sm120_moe_prewait_chain.py`（RV5） | D2' 的 launch 顺序、pdl 和逐位一致测试（§6） | 新增 |
| `python/fish_scales_ops/_ops/dense/sm120.py` | bsfp8 单 launch 16x64 规则加 `k_blocks <= 32`：down K=9728 M ≤ 16 改走已有的窄 N 长 K split-K（32x64，S=4，160 个 CTA） | 修 R1（b0db612 新加的规则没有 K 上限） |

保留 b0db612 的其余全部改动：WS-TMA 路由（bsfp8 大 M 明显变快）、越界 / 零维 / clobber / fence 修复，以及 host 侧按 `pdl != 0` 门控（`FSO_DISABLE_PDL=1` 时不带 PDL 属性、不 wait、不触发）。

## 2. 为什么慢（大白话）

5090 上小 M 的 GEMM 基本就是"把一整块权重从显存读一遍"，几微秒就做完。PDL（programmatic dependent launch）让下一个 kernel 在上一个还没结束时就先被调度上来：它可以先把**自己的权重**读进寄存器，等上一个 kernel 写完结果（`griddepcontrol.wait`）再去读输入 x。这样一串 GEMM 的权重流是首尾相接的，几乎不留空档。

b0db612 做 fix/sm120 审计时，把 sm120 每个 kernel 的 `griddepcontrol.wait` 都挪到了 kernel 第一行，并且去掉了所有"提前放行"（`launch_dependents`）。结果是：下一个 kernel 要等上一个完全结束才开始，开始以后还要先等一次，然后才去读权重——每个小 GEMM 都多出一段"启动 + 权重从显存过来"的空等。kernel 本身一条指令都没变（SASS 指令数、寄存器数相同；`FSO_DISABLE_PDL=1` 时两版一样快），慢的全是这段丢掉的重叠。官方表上（o1，同卡同会话），M ≤ 64 的 MXFP8 回退格子比 bb8a72c 慢 6–77%，最大的是 shared_gate_up M=16：2.14 → 3.80 µs。

两件事缺一不可（原型实测，T5 规格 §2.2）：只恢复提前放行，后继提前上来也只能在 wait 上空等，只回收 2–9%；只恢复 wait 前预取，后继根本不会提前上来，≈ 0；两者都恢复才回到 bb8a72c。

## 3. 为什么安全

- **wait 之前只读权重**。推理时权重在整个前向里是不变的（加载模型时准备好，没有任何 kernel 在推理中写它），所以提前读它不会读到旧值。x、x 的 scale、bias、residual 这些"上一个 kernel 写的东西"仍然全部在 wait 之后才读，输出也只在 wait 之后写。0.3.0 的同一个 kernel（`csrc/gemm/include/blockscale_gemm/arch/sm120/mxfp8/smallm_tc.cuh:38-39, 451-453`）就是这样写的："the first 8 are issued before griddepcontrol.wait (PDL): the weight is not produced by the previous kernel"。
- **提前放行只在本 kernel 自己的 wait 之后**（S4 的 R3）。后继 kernel 的 `griddepcontrol.wait` 会等前驱整个 grid 完成并把内存刷出，所以"何时放行"不影响后继看到的数据；又因为每个 kernel 都先 wait 再放行，两跳以前的 kernel 也一定已经完成。
- **wait 之前到底执行了什么：逐条列出，逐条核对**（协调者要求：不能只靠 `prewait_paths` v1.2，S3 第 8 轮审核 `~/fso-work/opt/reviews/S3_review8_20261211T010945Z/REVIEW.md` P13 找到它在谓词写、256 位加载、寄存器对高半、下标 / bank 3 常量读、ATOMS 返回值上会漏报）。做法：
  1. 范围：分支当前构建（e763f94）与 bdc58b3 构建相比变了的 20 个 cubin（8 个 smallm、8 个 DP tile、2 个量化、2 个 moe_combine）里的全部 40 个函数。7e55023 多出的 `quantize_1x32_grouped_gather` 也审过，同样 PASS，它现在与 bdc58b3 逐字节相同。
  2. 哪些指令在 wait 之前：沿用 v1.2 的 SASS 解析、控制流图和对 `pdl` 参数的常量传播（审核没有发现这部分有问题），取 `pdl = 1` 时"还没执行过 ACQBULK"就能到达的每一条指令。host 只给这些 kernel 传 0 或 1；传 0 时不带 PDL 属性启动。这样多条路径各自的 ACQBULK（smallm 有 2–5 个，按 M、K 分支）都算在内，不是"按地址排在第一个 ACQBULK 之前"。
  3. 每条读指令的地址从哪来：不用 v1.2 的 taint，另写了一遍（`runs/perf/t5_revert/prewait/hand_prewait_slice.py`）。在同一张图上做流敏感传播，P13 列的每一类都按保守方向处理：
     - 带谓词、谓词又不确定的写：合并旧值、新值和谓词本身的来源，不覆盖；
     - 宽加载：每个目的寄存器都带上 `MEM`（`.64/.128/.256`、两组目的寄存器的 `ENL2.256`、`LDTM.xN`、`LDSM.*.4`）；
     - 64 位寄存器对：`IMAD.WIDE` 的加数、`IADD.64`、`MOV.64` 都算上高半；
     - `c[0x0][R+imm]`、`c[0x3]` 等非立即数常量读，一律算不安全；
     - `ATOMS` / `LDS` / `LDSM` 的结果算 `MEM`；
     - 特殊寄存器只认线程号 / 块号（`SR_TID`、`SR_CTAID`、`SR_CgaCtaId`），时钟、`%smid`、计时器算不安全；
     - 谓词带来源：`SEL` 的选择谓词、`VOTE`、`P2R`、每条读的 guard、wait 之前每个条件分支的谓词，都一起检查。
  4. 判据：wait 之前的全局读，地址和 guard 只能来自以下几类。kernel 参数都是启动时传进来的值，不在显存里，前驱写不到：
     - 一个权重张量参数（smallm 的 W 或 SW）；
     - 4 字节整数参数；
     - 驱动常量（global memory 描述符 `c[0x0][0x358]`、栈指针、gridDim）；
     - 线程号、块号、立即数。

     wait 之前不许有任何写全局、L1 prefetch、下标常量读或 `PREEXIT`。TMA 描述符 prefetch 和 L2 prefetch 允许。
- **核对工具本身**：拿审核者的合成 kernel 原样跑一遍（sha256 在 `prewait/negctl/probe_cubins.sha256`）。P13 列出的每一类在 sm_100 和 sm_120a 上都判 FAIL：`pv_guardptrc` / `pv_guardptr` / `pv_guardc` / `pv_guardmul` / `pv_guardadd`、`pv_ld256*`、`pv_ldtm`、`pv_hi64*`、`pv_gcidx`、`pv_cb3*`、`pv_atoms`、`pv_clock` / `pv_smid` / `pv_gtimer`、`pv_vote` / `pv_sel*` / `pv_pmov`，以及 `rc_mem*`、`rc_otherptr`、`rc_ws`。只读 w 的 `rc_ok` 和 launch 常量 `pv_bdim` 判 PASS。
  - 有 4 个按 S3 判据应 FAIL、这里判 PASS：`pv_guardparam`、`pv_selparam`、`rc_etotal`、`rc_ldout`。它们地址里多了一个"白名单外的整数参数"。这是有意的判据差别：S3 要求参数和白名单逐项对上；T5 只关心会不会读到前驱写的显存，整数参数是启动参数，不可能是旧数据。
  - 本分支 smallm 权重读地址里出现的整数参数只有 N、K（见下表），与 S4 风格白名单的写法一致。

| 合成 kernel（S3 第 8 轮审核 `probes/`、`synthetic/`，原样） | sm_100 | sm_120a | 应为 |
|---|---|---|---|
| pv_atomg | FAIL | FAIL | FAIL |
| pv_atoms | FAIL | FAIL | FAIL |
| pv_bdim | PASS | PASS | PASS（launch 常量） |
| pv_cb3idx | FAIL | FAIL | FAIL |
| pv_cb3imm | FAIL | FAIL | FAIL |
| pv_clock | FAIL | FAIL | FAIL |
| pv_gcidx | FAIL | FAIL | FAIL |
| pv_gcimm | FAIL | FAIL | FAIL |
| pv_gtimer | FAIL | FAIL | FAIL |
| pv_guardadd | FAIL | FAIL | FAIL |
| pv_guardc | FAIL | FAIL | FAIL |
| pv_guardmul | FAIL | FAIL | FAIL |
| pv_guardparam | PASS | PASS | PASS（T5 判据：整数参数是 launch 常量） |
| pv_guardptr | FAIL | FAIL | FAIL |
| pv_guardptrc | FAIL | FAIL | FAIL |
| pv_hi64 | FAIL | FAIL | FAIL |
| pv_hi64mov | FAIL | FAIL | FAIL |
| pv_ld128 | FAIL | FAIL | FAIL |
| pv_ld256 | FAIL | FAIL | FAIL |
| pv_ld256b | FAIL | FAIL | FAIL |
| pv_ld256w0 | FAIL | FAIL | FAIL |
| pv_ld256w1 | FAIL | FAIL | FAIL |
| pv_ld256w3 | FAIL | FAIL | FAIL |
| pv_ld256w4 | FAIL | FAIL | FAIL |
| pv_ld256w6 | FAIL | FAIL | FAIL |
| pv_ld256w7 | FAIL | FAIL | FAIL |
| pv_lds | FAIL | FAIL | FAIL |
| pv_lds128 | FAIL | FAIL | FAIL |
| pv_ldsm | FAIL | FAIL | FAIL |
| pv_ldtm | FAIL | — | FAIL |
| pv_loopdata | FAIL | FAIL | FAIL |
| pv_looptrip | FAIL | FAIL | FAIL |
| pv_pair | FAIL | FAIL | FAIL |
| pv_pmov | FAIL | FAIL | FAIL |
| pv_s16 | FAIL | FAIL | FAIL |
| pv_selbool | FAIL | FAIL | FAIL |
| pv_selimm | FAIL | FAIL | FAIL |
| pv_selparam | PASS | PASS | PASS（同上） |
| pv_shfl | FAIL | FAIL | FAIL |
| pv_shflidx | FAIL | FAIL | FAIL |
| pv_smid | FAIL | FAIL | FAIL |
| pv_u8 | FAIL | FAIL | FAIL |
| pv_vote | FAIL | FAIL | FAIL |
| rc_etotal | PASS | PASS | PASS（同上） |
| rc_ldout | PASS | PASS | PASS（同上） |
| rc_mem | FAIL | FAIL | FAIL |
| rc_mem128 | FAIL | FAIL | FAIL |
| rc_mem64 | FAIL | FAIL | FAIL |
| rc_ok | PASS | PASS | PASS（只读 w，正对照） |
| rc_otherptr | FAIL | FAIL | FAIL |
| rc_ws | FAIL | FAIL | FAIL |

- **结果**：40 个函数全部 PASS（`prewait/HAND_PREWAIT_revert.md`，退出码 0）。bdc58b3 的同一批函数也全部 PASS（`HAND_PREWAIT_bdc58b3.md`）。
  - 8 个 DP tile、2 个量化、2 个 moe_combine 的 wait 前代码与 bdc58b3 逐条相同，只差 ACQBULK 后面那条 `PREEXIT` 和它的判定指令。wait 之前只有参数读、mbarrier 初始化（shared，本 CTA 私有）、TMA 描述符 prefetch（描述符在参数区）。
  - 8 个 smallm 的 wait 前全局读全部是 W / SW（每函数 45 / 54 / 90 条，都是 `LDG.E.CONSTANT` 和 `LDG.E.NA.64.CONSTANT`）。地址叶子只有：
    - W 指针 + K + 线程 / 块号；
    - 或 SW 指针 + N、K + 线程 / 块号。

    少数几条（每函数 1–2 条）叶子同时含 W 和 SW。原因是同一个寄存器在不同 guard 下装 W 或 SW 的地址，保守合并后两个都算上，仍然只是权重。
  - 整个 wait 前区域没有：
    - shared 读、ATOMS；
    - 下标常量读或 bank 3 常量读；
    - 时钟 / smid；
    - 写；
    - `PREEXIT`（R3 成立：放行都在本 kernel 自己的 wait 之后）；
    - 不经过 wait 就到达的 EXIT。

| cubin（函数数） | wait 前指令数 bdc58b3 → RV | RV：wait 前全局读（W / SW 权重） | RV：其余访存类 | RV：wait 前读的常量（参数序号:T=张量 / I=整数；DRV=驱动常量） | RV 判定 |
|---|---|---|---|---|---|
| dense_mxfp8_bf16_16x128（2，相同） | 41 → 41 | 0 | BRANCH 1, DESC_PREFETCH 2, MBARRIER_INIT 12 | DRV:0x348 DRV:0x37c P#17:I | PASS |
| dense_mxfp8_bf16_16x64（2，相同） | 45 → 45 | 0 | BRANCH 1, DESC_PREFETCH 2, MBARRIER_INIT 16 | DRV:0x348 DRV:0x37c P#17:I | PASS |
| dense_mxfp8_bf16_32x64（2，相同） | 41 → 41 | 0 | BRANCH 1, DESC_PREFETCH 2, MBARRIER_INIT 12 | DRV:0x348 DRV:0x37c P#17:I | PASS |
| dense_mxfp8_bf16_64x64（2，相同） | 37 → 37 | 0 | BRANCH 1, DESC_PREFETCH 2, MBARRIER_INIT 8 | DRV:0x348 DRV:0x37c P#17:I | PASS |
| dense_mxfp8_quant_16x128（2，相同） | 41 → 41 | 0 | BRANCH 1, DESC_PREFETCH 2, MBARRIER_INIT 12 | DRV:0x348 DRV:0x37c P#16:I | PASS |
| dense_mxfp8_quant_16x64（2，相同） | 45 → 45 | 0 | BRANCH 1, DESC_PREFETCH 2, MBARRIER_INIT 16 | DRV:0x348 DRV:0x37c P#16:I | PASS |
| dense_mxfp8_quant_32x64（2，相同） | 41 → 41 | 0 | BRANCH 1, DESC_PREFETCH 2, MBARRIER_INIT 12 | DRV:0x348 DRV:0x37c P#16:I | PASS |
| dense_mxfp8_quant_64x64（2，相同） | 37 → 37 | 0 | BRANCH 1, DESC_PREFETCH 2, MBARRIER_INIT 8 | DRV:0x348 DRV:0x37c P#16:I | PASS |
| dense_smallm_bf16x_m16_rt1（2，相同） | 12 → 151 | 45（其中 1 条 W/SW 合并） | BRANCH 3 | DRV:0x358 DRV:0x370 DRV:0x37c P#12:I P#1:T P#2:T P#6:I P#7:I P#8:I | PASS |
| dense_smallm_bf16x_m8_rt1（2，相同） | 19 → 142 | 45（其中 1 条 W/SW 合并） | BRANCH 2 | DRV:0x358 DRV:0x370 DRV:0x37c P#12:I P#1:T P#2:T P#6:I P#7:I P#8:I | PASS |
| dense_smallm_bf16x_m8（2，相同） | 19 → 142 | 54（其中 2 条 W/SW 合并） | BRANCH 2 | DRV:0x358 DRV:0x370 DRV:0x37c P#12:I P#1:T P#2:T P#6:I P#7:I P#8:I | PASS |
| dense_smallm_bf16x（2，相同） | 13 → 285 | 90（其中 2 条 W/SW 合并） | BRANCH 4 | DRV:0x358 DRV:0x370 DRV:0x37c P#12:I P#1:T P#2:T P#6:I P#7:I P#8:I | PASS |
| dense_smallm_prequant_m16_rt1（2，相同） | 10 → 151 | 45（其中 1 条 W/SW 合并） | BRANCH 2 | DRV:0x358 DRV:0x370 DRV:0x37c P#14:I P#2:T P#3:T P#7:I P#8:I P#9:I | PASS |
| dense_smallm_prequant_m8_rt1（2，相同） | 20 → 146 | 45（其中 1 条 W/SW 合并） | BRANCH 2 | DRV:0x358 DRV:0x370 DRV:0x37c P#14:I P#2:T P#3:T P#8:I P#9:I | PASS |
| dense_smallm_prequant_m8（2，相同） | 20 → 142 | 54 | BRANCH 2 | DRV:0x358 DRV:0x370 DRV:0x37c P#14:I P#2:T P#3:T P#8:I P#9:I | PASS |
| dense_smallm_prequant（2，相同） | 13 → 290 | 90（其中 2 条 W/SW 合并） | BRANCH 6 | DRV:0x358 DRV:0x370 DRV:0x37c P#14:I P#2:T P#3:T P#7:I P#8:I P#9:I | PASS |
| moe_combine（2，相同） | 17 → 18 | 0 | BRANCH 1 | DRV:0x358 DRV:0x37c P#11:I P#6:I P#8:I | PASS |
| moe_combine_small（2，相同） | 17 → 18 | 0 | BRANCH 1 | DRV:0x358 DRV:0x37c P#11:I P#6:I P#8:I | PASS |
| quantize_1x32_grouped_gather（2，相同） | 21 → 22 | 0 | BRANCH 1 | DRV:0x358 DRV:0x370 DRV:0x37c P#0:T P#10:I P#12:I P#2:T P#8:I | PASS |
| silu_chunk_mul_quantize_1x32_grouped（2，相同） | 20 → 21 | 0 | BRANCH 1 | DRV:0x358 DRV:0x370 DRV:0x37c P#0:T P#10:I P#2:T P#6:I P#9:I | PASS |
| silu_chunk_mul_quantize_1x32（2，相同） | 18 → 19 | 0 | BRANCH 1 | DRV:0x358 DRV:0x370 DRV:0x37c P#0:T P#1:T P#7:I P#8:I | PASS |

- **手工走一遍（`dense_smallm_bf16x_m16_rt1`，0x0210–0x0860）**：
  - `LDCU.64 UR14, c[0x0][0x390]` 是参数 +0x10，即 W 指针（#1）；`LDCU.64 UR6, c[0x0][0x3a0]` 是参数 +0x20，即 SW 指针（#2）。
  - W 地址 `R36:R37 = IMAD.WIDE.U32(R3, K, (tid·8 & 0x18 | tid & 0xe0) + UR14)`，其中行号 `R3 = ctaid.x·16 + (lane >> 2)`。8 条 `LDG.E.NA.64.CONSTANT [R36.64 + 0x100·j]` 读这一行的前 8 个 k 块；`R2 = R36 + 8·K` 是下 8 行，同样读。
  - SW 地址 `R34:R35 = UR6 + 4·((tid >> 7)·N + (行号 | (tid & 1)·8))`，每次加 `8·N` 字节取下一个 k 块的 scale。
  - guard `P1–P6` 只由 `R33` 算出，`R33` 是本线程要预取的 k 组数，由 K 和 `tid >> 5` 算出。
  - 两个分支的谓词：M（#6）减 `ctaid.y·16`、K > 2048、`ctaid.x` 对 N/16 的越界判断。
  - x（#0）、bias（#3）、res（#4）、D（#5）的指针在 wait 之前根本没有被读进寄存器。
  - 完整指令表见附录。
- **v1.2 的结果作为旁证**：S4 的 `prewait_paths.py` 1.2 原样拷贝（sha256 与 S4 归档一致，自检 33/33），白名单加 4 条 smallm 权重项（`prewait/allow_t5_entries.tsv`）。全部 232 个 sm_120a 函数里，与 bdc58b3 相比唯一变化的是这 16 个 smallm 函数，从 OK 变成 PREWAIT_MEM，gate PASS（`prewait/PREWAIT_SUMMARY.md`）。其余 4 个 gate_pdl1 FAIL、46 个 gate_pdl2 FAIL 与 bdc58b3 逐个相同：
  - 4 个是不带 PDL 启动的权重量化 / repack / p2p 自检；
  - 46 个是 MoE grouped 的 `pdl == 2` 分支，host 从不传 2，见 §5。
- **op 自己拷贝权重的那一处（RV3）**：
  - 问题：`linear_mxfp8_raw` / `linear_mxfp8_bf16x` 遇到不连续的 W 会执行 `w.contiguous()`，遇到不规范的 SW 会执行 `sw.t().contiguous().t()`（`_ops/dense/sm120.py` 的 `_validate_mxfp8_scales`）。这时紧挨着的前驱就是写 W / SW 的拷贝 kernel，wait 前读它们不安全。
  - 修法：只要这次调用发生了拷贝，smallm 就以 pdl = 0 启动：不带 PDL 属性，不 wait，不触发，等拷贝完成才开始。路由、tile、kernel 都不变；bf16x 退到 raw 的路径也把这个标志带下去。DP / split-K kernel 本来就在 wait 之后才读 W，不受影响。
  - 不规范的 SW 在公开 op 里会先被 `raw_flat_i32` 拒绝（ValueError），只有直接调 backend 方法才会走到那次拷贝，测试两种情况都覆盖了。
  - op 之外的 wrapper（RV4）：`compat.linear_mxfp8` 原来在调 op 之前自己拷贝 W，op 就看不到这次拷贝，所以改成把 W 原样交给 op。
  - 其余 wrapper 都查过，只有这一处会在 smallm 之前拷贝 W / SW：
    - `dense/__init__.py` 的 `_gemm` 把 `weight` / `scale` 原样传下去；
    - `_gemm_quantized` 和 bsfp8 路径虽然拷贝权重，但走的 `linear_mxfp8_quantized_raw` / bsfp8 kernel 都是在 wait 之后才读 W；
    - `gemm/mxfp8.py` 里专家权重的拷贝和量化发生在准备权重的时候，不在每次调用里。
  - 测试覆盖：`compat.linear_mxfp8` 用例，以及 bf16x 退回 raw 的用例（x 按 8B 对齐但不是 16B 对齐）。
- **跨 kernel 的不变量**：可能产出权重的 kernel（`quantize_1x32_packed`、`quantize_1x32_fp32`、`quantize_1x128_*`、`quantize_128x128`、`repack_ue8m0_*`）永远不许提前触发，因为 smallm 在 wait 前读 W / SW。
  - **这一条是必要条件，不是充分条件，剩下一个残余风险。用户已决定选 (a)：接受这个风险，保留 raw 入口默认的 wait 前预取（2026-12-11）。**
    - 风险是什么：一个不提前触发的前驱（torch 的 copy、权重量化 kernel）也会在自己的 grid 全部结束时隐式放行后继。smallm 这时开始在 wait 前读 W，而前驱写 W 的内存可见性没有经过 `griddepcontrol.wait` 的正式保证。
    - op 自己拷贝的情形另作处理：那次调用读的是 op 自己刚写的缓冲区，所以用 pdl = 0 换回完整的 stream 顺序。这是正确性要求，不是策略选择。
    - 调用方在同一个 stream 上"刚量化完 W 就立刻调 raw 入口"（例如 `compat.quantize_1x32_fp8(W)` 后马上 `compat.linear_mxfp8`）仍属于这种情形。
    - 目前的实测都没有出错：审核者的负向场景三组、每组 5400 次比较，压力探针 18 个配置，都是 0 次不一致（T5RV 审核报告 §3）。但这不是保证。三组里只有"RV2、PDL 开"这一组真正走到了有风险的组合（wait 前读、前驱是权重量化）；"RV2、PDL 关"和"B0、PDL 开"是对照组。
    - 正常推理流程在加载时量化权重（`prepare_weight` / `prepare_experts`），不受影响。
    - 前提已写进 raw / compat 入口的 docstring（`compat.linear_mxfp8`、`fish_scales_ops::linear_mxfp8_raw`、`linear_mxfp8_bf16x`）：
      - 权重必须在调用之前就位，也就是在加载时量化或准备好；
      - 不要在同一个 stream 上量化 W 之后、中间什么也不隔就立刻调 raw GEMM；
      - 原因：GEMM 可能在前一个 kernel 还没结束时就开始读权重。
    - 当时列出的选项与代价，留作记录：
      - (a) 已选，也就是当前实现：形式上留一个残余风险，不付性能代价。
      - (b) raw 入口默认不做 wait 前预取：等于放弃官方 raw 入口表上 smallm 的主要恢复。T5 规格 §0 / §7 里，只恢复提前触发时 raw 入口的小 M 格子只回收 2–9%，34 个 SMALLM_PDL 的 LOSS 点仍是 LOSS。
      - (c) 加关键字参数由调用方声明权重是静态的：效果取决于默认值。默认"非静态"时，对所有不传这个参数的调用方都等于 (b)，包括官方 harness；默认"静态"时等于 (a)。两种默认都要改 0.3.0 的 op schema。
  - 这一条已写在每个提前触发的位置（35 处）、这几个 kernel 的序言，以及 `dense_smallm.py` 的模块说明里。
  - 今天的 SASS 里它们都没有 PREEXIT，本分支和 bdc58b3 一样（下表由 `make_revert_tables.py` 直接数 `cuobjdump -sass`）。`quantize_128x128` 和 repack 根本没有 PDL 序言，启动时也不带 PDL 属性。
  - S4 的 sm120 白名单含量化 kernel，合入时必须把这几个排除。

| kernel（可能产出权重） | 本分支：函数 / ACQBULK / PREEXIT | bdc58b3：函数 / ACQBULK / PREEXIT |
|---|---|---|
| `quantize_1x32_packed` | 2 / 2 / 0 | 2 / 2 / 0 |
| `quantize_1x32_fp32` | 2 / 2 / 0 | 2 / 2 / 0 |
| `quantize_128x128` | 1 / 0 / 0 | 1 / 0 / 0 |
| `quantize_1x128_packed` | 2 / 2 / 0 | 2 / 2 / 0 |
| `quantize_1x128_fp32` | 2 / 2 / 0 | 2 / 2 / 0 |
| `repack_ue8m0_per_row` | 1 / 0 / 0 | 1 / 0 / 0 |
| `repack_ue8m0_expand_n` | 1 / 0 / 0 | 1 / 0 / 0 |

- **没有恢复的那一处 wait 前读**：MoE grouped kernel 的旧顺序（`pdl == 2` 分支）在 wait 之前读 `masked_m` / `blk0`（routing 的输出，不是权重），按"只允许读权重"的规则不恢复，host 仍然只传 0/1（§5）。

## 4. 验证

### 4.1 CPU
- 7 道门禁（`runs/perf/t5_revert/gates_revert.log`，对照同样只构建 sm_120a 的干净 bdc58b3 拷贝 `gates_bdc58b3_copy.log`）：6/7 通过，Gate 7 失败与 bdc58b3 逐字相同（`sm_100f:repack_ue8m0_per_row_sm100` 不可达，main 的已知问题，合并 fix_sm100 后消失）；Gate 6 唯一差别 `dense_smallm_prequant_sm120` REG 203 → 202。
- 构建：`libfso_kernels_sm120a.so` sha256 `de8cac6d…`（7e55023）/ `9498a445…`（e763f94，与实测变体 vG 逐字节相同）。e763f94 与 bdc58b3 的构建相比只差 20 个 cubin（8 个 smallm、8 个 DP tile、2 个量化、2 个 moe_combine）；与 7e55023 只差 `quantize_1x32_grouped_gather` 一个。
- 门禁在两个提交上都跑了（`gates_revert.log`、`gates_rv2.log`），输出逐字相同。

### 4.2 正确性（GPU）
新测试（`tests/dense/test_sm120_weight_copy_pdl.py`）和 dense 正确性测试，结果取自 junit xml（`rv4/`、`rv3/`）：

| 运行（卡 3，各自一次 gpulock） | 被测代码 | tests | failures | errors | skipped | 时间 s |
|---|---|---|---|---|---|---|
| 新测试（11 种调用 × 3 个形状），PDL 开 | RV4 | 3 | 0 | 0 | 0 | 2.1 |
| 新测试，`FSO_DISABLE_PDL=1`（此时默认 pdl 也是 0，只是 sanity） | RV4 | 3 | 0 | 0 | 0 | 1.9 |
| tests/dense/test_dense_correctness.py，PDL 开 | RV4 | 7 | 0 | 0 | 0 | 9.9 |
| 负对照：新测试跑在 4d53455 上，应当失败（compat 用例 pdl=1） | 4d53455 + 新测试 | 3 | 3 | 0 | 0 | 1.7 |
| 负对照（上一版测试）：跑在 e763f94 上，应当失败 | e763f94 + 上一版测试 | 3 | 3 | 0 | 0 | 2.0 |
| 上一版测试，PDL 开（4d53455 时） | RV3 | 3 | 0 | 0 | 0 | 2.0 |

`bench/verify_parity_030_vs_v2.py --fso-030-path ~/fso-030-kit/python --fso-v2-path <arm>`（0.3.0 kit 对 V2，RV / B0 / RV2 在卡 1，RV3 / RV4 / RV5 / RV6 在卡 3；命令与起止时间在 `rv/`、`rv2/`、`rv3/` 的 `commands.txt`）：

| 臂 | 文件 | total | passed | failed | all_pass |
|---|---|---|---|---|---|
| RV | `rv/parity_RV_5090.json` | 219 | 219 | 0 | True |
| B0 | `rv/parity_B0_5090.json` | 219 | 219 | 0 | True |
| RV2 | `rv2/parity_RV2_5090.json` | 219 | 219 | 0 | True |
| RV3 | `rv3/parity_RV3_5090.json` | 219 | 219 | 0 | True |
| RV4 | `rv4/parity_RV4_5090.json` | 219 | 219 | 0 | True |
| RV5 | `rv5/parity_RV5_5090.json` | 219 | 219 | 0 | True |
| RV6 | `rv6/parity_RV6_5090.json` | 219 | 219 | 0 | True |

输出逐位对照（参照 = B0 PDL 开；脚本：S4 的 `bitcheck.py` / `moe_bitcheck.py` 原样拷贝，T5 的 `t5_bitcheck_prequant.py`、`t5_bitcheck_bsfp8.py`；eager + CUDA graph 重放 3 次）：

| 臂 | PDL | 用例 | 与 B0 逐位相同、graph == eager、无 NaN/Inf |
|---|---|---|---|
| B0 | 关 | 131 | 131/131 |
| B0 | 开 | 131 | 131/131 |
| RV | 关 | 131 | 126/131 |
| RV | 开 | 131 | 126/131 |
| RV2 | 关 | 131 | 126/131 |
| RV2 | 开 | 131 | 126/131 |
| RV3 | 关 | 131 | 126/131 |
| RV3 | 开 | 131 | 126/131 |
| RV5 | 关 | 131 | 126/131 |
| RV5 | 开 | 131 | 126/131 |
| RV6 | 关 | 131 | 126/131 |
| RV6 | 开 | 131 | 126/131 |

与 B0 不同的用例（应当只有 R1 改路由的 bsfp8 down 2560×9728 M ≤ 16）：

| 臂 | PDL | 用例 | cos(RV, bf16 参考) | cos(B0, bf16 参考) |
|---|---|---|---|---|
| RV | off | bsfp8_2560x9728 M=1 | 0.999314 | 0.999315 |
| RV | off | bsfp8_2560x9728 M=2 | 0.999284 | 0.999286 |
| RV | off | bsfp8_2560x9728 M=4 | 0.999287 | 0.999289 |
| RV | off | bsfp8_2560x9728 M=8 | 0.99929 | 0.999291 |
| RV | off | bsfp8_2560x9728 M=16 | 0.999293 | 0.999294 |
| RV | on | bsfp8_2560x9728 M=1 | 0.999314 | 0.999315 |
| RV | on | bsfp8_2560x9728 M=2 | 0.999284 | 0.999286 |
| RV | on | bsfp8_2560x9728 M=4 | 0.999287 | 0.999289 |
| RV | on | bsfp8_2560x9728 M=8 | 0.99929 | 0.999291 |
| RV | on | bsfp8_2560x9728 M=16 | 0.999293 | 0.999294 |
| RV2 | off | bsfp8_2560x9728 M=1 | 0.999314 | 0.999315 |
| RV2 | off | bsfp8_2560x9728 M=2 | 0.999284 | 0.999286 |
| RV2 | off | bsfp8_2560x9728 M=4 | 0.999287 | 0.999289 |
| RV2 | off | bsfp8_2560x9728 M=8 | 0.99929 | 0.999291 |
| RV2 | off | bsfp8_2560x9728 M=16 | 0.999293 | 0.999294 |
| RV2 | on | bsfp8_2560x9728 M=1 | 0.999314 | 0.999315 |
| RV2 | on | bsfp8_2560x9728 M=2 | 0.999284 | 0.999286 |
| RV2 | on | bsfp8_2560x9728 M=4 | 0.999287 | 0.999289 |
| RV2 | on | bsfp8_2560x9728 M=8 | 0.99929 | 0.999291 |
| RV2 | on | bsfp8_2560x9728 M=16 | 0.999293 | 0.999294 |
| RV3 | off | bsfp8_2560x9728 M=1 | 0.999314 | 0.999315 |
| RV3 | off | bsfp8_2560x9728 M=2 | 0.999284 | 0.999286 |
| RV3 | off | bsfp8_2560x9728 M=4 | 0.999287 | 0.999289 |
| RV3 | off | bsfp8_2560x9728 M=8 | 0.99929 | 0.999291 |
| RV3 | off | bsfp8_2560x9728 M=16 | 0.999293 | 0.999294 |
| RV3 | on | bsfp8_2560x9728 M=1 | 0.999314 | 0.999315 |
| RV3 | on | bsfp8_2560x9728 M=2 | 0.999284 | 0.999286 |
| RV3 | on | bsfp8_2560x9728 M=4 | 0.999287 | 0.999289 |
| RV3 | on | bsfp8_2560x9728 M=8 | 0.99929 | 0.999291 |
| RV3 | on | bsfp8_2560x9728 M=16 | 0.999293 | 0.999294 |
| RV5 | off | bsfp8_2560x9728 M=1 | 0.999314 | 0.999315 |
| RV5 | off | bsfp8_2560x9728 M=2 | 0.999284 | 0.999286 |
| RV5 | off | bsfp8_2560x9728 M=4 | 0.999287 | 0.999289 |
| RV5 | off | bsfp8_2560x9728 M=8 | 0.99929 | 0.999291 |
| RV5 | off | bsfp8_2560x9728 M=16 | 0.999293 | 0.999294 |
| RV5 | on | bsfp8_2560x9728 M=1 | 0.999314 | 0.999315 |
| RV5 | on | bsfp8_2560x9728 M=2 | 0.999284 | 0.999286 |
| RV5 | on | bsfp8_2560x9728 M=4 | 0.999287 | 0.999289 |
| RV5 | on | bsfp8_2560x9728 M=8 | 0.99929 | 0.999291 |
| RV5 | on | bsfp8_2560x9728 M=16 | 0.999293 | 0.999294 |
| RV6 | off | bsfp8_2560x9728 M=1 | 0.999314 | 0.999315 |
| RV6 | off | bsfp8_2560x9728 M=2 | 0.999284 | 0.999286 |
| RV6 | off | bsfp8_2560x9728 M=4 | 0.999287 | 0.999289 |
| RV6 | off | bsfp8_2560x9728 M=8 | 0.99929 | 0.999291 |
| RV6 | off | bsfp8_2560x9728 M=16 | 0.999293 | 0.999294 |
| RV6 | on | bsfp8_2560x9728 M=1 | 0.999314 | 0.999315 |
| RV6 | on | bsfp8_2560x9728 M=2 | 0.999284 | 0.999286 |
| RV6 | on | bsfp8_2560x9728 M=4 | 0.999287 | 0.999289 |
| RV6 | on | bsfp8_2560x9728 M=8 | 0.99929 | 0.999291 |
| RV6 | on | bsfp8_2560x9728 M=16 | 0.999293 | 0.999294 |

### 4.3 性能（官方 harness）
- 协议：`bench/run_perf.py`（bdc58b3 的 harness，未改）`--lock official/5090_gpu1_t5.lock.json`，每个格子一个新的 `--worker` 子进程，冷 L2 权重轮换，CUDA graph 重放。
  - o1（2026-12-10 23:19 – 12-11 01:23Z）：030 A0 B0 pS pFM2，正序 + 倒序，`--ms 1,2,4,8,16,32,64,128,256`，steps = dense_A/B/C + MoE 五张表。
  - o2：RV B0 B0 RV，同一配置。
  - o3d：dense_A/B/C 在 M = 96、160、192，030 A0 B0 RV 正序 + 倒序。
  - o3m：mlp_fwd 全 M 网格，A0 B0 RV 正序 + 倒序。
  - o4：e763f94 的 MoE 五张表，RV2 B0 B0 RV2。dense 表和 mlp_fwd 用到的 cubin 在 RV 和 RV2 之间逐字节相同（只差 MoE layer 专用的 gather 量化），所以 dense 行用 RV 的数。
  - 命令、起止时间、退出码在 `official/commands.txt`，每遍原样拷回 `official/<遍>_<臂>/`。
- 卫生（只在卡 1；每遍开始 / 结束记录 `nvidia-smi --query-compute-apps`；出现别人的进程或 > 250 W 的采样就丢弃重跑）：

| 遍 | 卡（run_perf.log preflight） | 采样数 | 最大 W | > 250 W 的采样 |
|---|---|---|---|---|
| o2f_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 3754 | 222.1 | 0 |
| o2f_RV | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 3811 | 207.9 | 0 |
| o2r_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 3766 | 201.8 | 0 |
| o2r_RV | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 3811 | 208.1 | 0 |
| o3df_030 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 701 | 206.6 | 0 |
| o3df_A0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 722 | 201.8 | 0 |
| o3df_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 722 | 186.5 | 0 |
| o3df_RV | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 733 | 195.7 | 0 |
| o3dr_030 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 697 | 213.7 | 0 |
| o3dr_A0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 730 | 200.7 | 0 |
| o3dr_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 717 | 193.2 | 0 |
| o3dr_RV | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 727 | 205.8 | 0 |
| o3mf_A0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 952 | 583.6 | 86 |
| o3mf_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 917 | 585.2 | 87 |
| o3mf_RV | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 912 | 576.6 | 87 |
| o3mr_A0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 907 | 584.1 | 87 |
| o3mr_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 949 | 579.9 | 87 |
| o3mr_RV | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 885 | 578.3 | 90 |
| o4f_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1713 | 152.9 | 0 |
| o4f_RV2 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1770 | 156.4 | 0 |
| o4r_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1732 | 150.8 | 0 |
| o4r_RV2 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1767 | 151.8 | 0 |
| o5df_RV4 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 2019 | 213.3 | 0 |
| o5df_RV5 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 2022 | 201.7 | 0 |
| o5dr_RV4 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 2012 | 203.2 | 0 |
| o5dr_RV5 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 2016 | 212.4 | 0 |
| o5mf_030 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1665 | 157.7 | 0 |
| o5mf_A0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1719 | 151.7 | 0 |
| o5mf_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1729 | 151.0 | 0 |
| o5mf_RV5 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1711 | 150.1 | 0 |
| o5mr_030 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1692 | 161.6 | 0 |
| o5mr_A0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1720 | 153.0 | 0 |
| o5mr_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1727 | 149.2 | 0 |
| o5mr_RV5 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1717 | 153.1 | 0 |
| o6mf_030 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1689 | 164.9 | 0 |
| o6mf_A0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1745 | 149.3 | 0 |
| o6mf_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1713 | 155.5 | 0 |
| o6mf_RV6 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1726 | 153.6 | 0 |
| o6mr_030 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1694 | 154.9 | 0 |
| o6mr_A0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1722 | 153.1 | 0 |
| o6mr_B0 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1707 | 146.6 | 0 |
| o6mr_RV6 | GPU-bc5c3881-1beb-8da3-df18-9d926612ceed 00000000:A1:00.0 | 1721 | 143.2 | 0 |

- `official/nvsmi_apps.txt`：84 条起止记录，所测卡（卡 1 = GPU-bc5c3881…，rv3–rv6 为卡 3 = GPU-12f78813…）上列出的计算进程 0 行
- `rv/nvsmi_apps.txt`：12 条起止记录，所测卡（卡 1 = GPU-bc5c3881…，rv3–rv6 为卡 3 = GPU-12f78813…）上列出的计算进程 0 行
- `rv2/nvsmi_apps.txt`：6 条起止记录，所测卡（卡 1 = GPU-bc5c3881…，rv3–rv6 为卡 3 = GPU-12f78813…）上列出的计算进程 0 行
- `rv3/nvsmi_apps.txt`：16 条起止记录，所测卡（卡 1 = GPU-bc5c3881…，rv3–rv6 为卡 3 = GPU-12f78813…）上列出的计算进程 0 行
- `rv4/nvsmi_apps.txt`：10 条起止记录，所测卡（卡 1 = GPU-bc5c3881…，rv3–rv6 为卡 3 = GPU-12f78813…）上列出的计算进程 0 行
- `rv5/nvsmi_apps.txt`：28 条起止记录，所测卡（卡 1 = GPU-bc5c3881…，rv3–rv6 为卡 3 = GPU-12f78813…）上列出的计算进程 12 行（/home/aniya/venvs/fso-481/bin/python）
- `rv6/nvsmi_apps.txt`：20 条起止记录，所测卡（卡 1 = GPU-bc5c3881…，rv3–rv6 为卡 3 = GPU-12f78813…）上列出的计算进程 4 行（/home/aniya/venvs/fso-481/bin/python）

- **0.3.0 和 bb8a72c 的参照值是跨会话的**：表里的 030、A0 列取自 o1（2026-12-10 23:19 – 12-11 01:23Z），比 o2 早约 2 小时，比 o4 早约 3 小时；o2 / o4 里同时测了 B0，用它检查漂移（下一行），漂移不超过 0.5%。独立审核者在卡 3 上做了同一会话里交错的抽查（030 / B0 / RV2），结论相同（审核报告 §4.2）。
- 漂移检查：B0(o2) / B0(o1)：323 格，中位数 1.0000，最小 0.9963，最大 1.0048；B0(o4) / B0(o1)：89 格，中位数 1.0000，最小 0.9981，最大 1.0016
- 计数（M ≤ 256 的官方格子；"恢复"= RV ≤ bb8a72c × 1.02，"慢于 main"= RV > main × 1.02）：

| 组 | 格子 | B0 比 bb8a72c 慢 > 3% | 其中 RV ≤ bb8a72c × 1.02 | RV 比 main 慢 > 2% | 对 0.3.0 > +2%：B0 → RV（有 0.3.0 的格子数） |
|---|---|---|---|---|---|
| MoE | 89 | 35 | 19 | 0 | 11 → 5 (89) |
| dense bsfp8 | 156 | 2 | 2 | 0 | 8 → 3 (156) |
| dense mxfp8 | 156 | 75 | 50 | 0 | 46 → 7 (156) |
| mlp_fwd | 34 | 3 | 0 | 0 | 0 → 0 (0) |

- 未达标 / 慢于 main 的格子：

| 类型 | 组 | 行 | 030 | A0 | B0 | RV | RV/A0 | RV/B0 | RV/030 |
|---|---|---|---|---|---|---|---|---|---|
| 未恢复到 bb8a72c | o1+o2 | qwen3_4b wo mxfp8 M=128 | 11.970 | 9.483 | 11.008 | 11.033 | 1.163 | 1.002 | 0.922 |
| 未恢复到 bb8a72c | o1+o2 | qwen3_4b wo mxfp8 M=256 | 15.840 | 12.043 | 14.266 | 14.268 | 1.185 | 1.000 | 0.901 |
| 未恢复到 bb8a72c | o1+o2 | qwen3_4b down mxfp8 M=128 | 20.747 | 19.069 | 20.069 | 20.075 | 1.053 | 1.000 | 0.968 |
| 未恢复到 bb8a72c | o1+o2 | qwen3_4b down mxfp8 M=256 | 25.500 | 23.210 | 24.901 | 24.883 | 1.072 | 0.999 | 0.976 |
| 未恢复到 bb8a72c | o1+o2 | qwen3_30a3_dense wo mxfp8 M=128 | 11.010 | 8.797 | 9.490 | 9.488 | 1.079 | 1.000 | 0.862 |
| 未恢复到 bb8a72c | o1+o2 | qwen3_30a3_dense wo mxfp8 M=256 | 14.282 | 10.981 | 12.616 | 12.623 | 1.150 | 1.001 | 0.884 |
| 未恢复到 bb8a72c | o1+o2 | qwen3_35a3_dense wo mxfp8 M=128 | 11.012 | 8.791 | 9.491 | 9.493 | 1.080 | 1.000 | 0.862 |
| 未恢复到 bb8a72c | o1+o2 | qwen3_35a3_dense wo mxfp8 M=256 | 14.293 | 10.983 | 12.628 | 12.624 | 1.149 | 1.000 | 0.883 |
| 未恢复到 bb8a72c | o1+o2 | qwen3_35a3_dense gdn_out_proj mxfp8 M=128 | 11.012 | 8.780 | 9.513 | 9.504 | 1.082 | 0.999 | 0.863 |
| 未恢复到 bb8a72c | o1+o2 | qwen3_35a3_dense gdn_out_proj mxfp8 M=256 | 14.295 | 10.987 | 12.624 | 12.627 | 1.149 | 1.000 | 0.883 |
| 未恢复到 bb8a72c | o6m | qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=1 | 13.899 | 13.158 | 15.014 | 13.428 | 1.021 | 0.894 | 0.966 |
| 未恢复到 bb8a72c | o6m | qwen3_35a3 fso_mxfp8_grouped:gate_up  M=1 | 11.962 | 11.472 | 12.302 | 12.303 | 1.072 | 1.000 | 1.029 |
| 未恢复到 bb8a72c | o6m | qwen3_35a3 fso_mxfp8_grouped:gate_up  M=2 | 22.188 | 20.854 | 22.535 | 22.533 | 1.081 | 1.000 | 1.016 |
| 未恢复到 bb8a72c | o6m | qwen3_35a3 fso_mxfp8_grouped:gate_up  M=4 | 40.597 | 38.645 | 40.062 | 40.055 | 1.036 | 1.000 | 0.987 |
| 未恢复到 bb8a72c | o6m | qwen3_35a3 fso_mxfp8_grouped:down  M=1 | 5.977 | 5.792 | 7.498 | 7.485 | 1.292 | 0.998 | 1.252 |
| 未恢复到 bb8a72c | o6m | qwen3_35a3 fso_mxfp8_grouped:down  M=2 | 11.534 | 10.291 | 12.374 | 12.390 | 1.204 | 1.001 | 1.074 |
| 未恢复到 bb8a72c | o6m | qwen3_35a3 fso_mxfp8_grouped:down  M=4 | 20.647 | 19.197 | 21.161 | 21.134 | 1.101 | 0.999 | 1.024 |
| 未恢复到 bb8a72c | o6m | qwen3_35a3 fso_mxfp8_grouped:down  M=8 | 38.936 | 37.159 | 38.633 | 38.651 | 1.040 | 1.000 | 0.993 |
| 未恢复到 bb8a72c | o6m | qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=2 | 23.683 | 22.654 | 24.168 | 23.217 | 1.025 | 0.961 | 0.980 |
| 未恢复到 bb8a72c | o6m | qwen3_30a3 fso_mxfp8_grouped:gate_up  M=1 | 17.226 | 16.186 | 17.185 | 17.183 | 1.062 | 1.000 | 0.997 |
| 未恢复到 bb8a72c | o6m | qwen3_30a3 fso_mxfp8_grouped:down  M=1 | 9.345 | 7.685 | 9.501 | 9.497 | 1.236 | 1.000 | 1.016 |
| 未恢复到 bb8a72c | o6m | qwen3_30a3 fso_mxfp8_grouped:down  M=2 | 16.508 | 15.628 | 16.928 | 16.921 | 1.083 | 1.000 | 1.025 |
| 未恢复到 bb8a72c | o6m | qwen3_30a3 fso_mxfp8_grouped:down  M=4 | 28.712 | 27.119 | 28.382 | 28.392 | 1.047 | 1.000 | 0.989 |
| 未恢复到 bb8a72c | o6m | qwen3_35a3_padded fso_mxfp8_layer:layer bucket=32,live=1 M=32 | 22.947 | 21.438 | 23.610 | 21.956 | 1.024 | 0.930 | 0.957 |
| 未恢复到 bb8a72c | o6m | qwen3_35a3_padded fso_mxfp8_layer:layer bucket=64,live=1 M=64 | 23.423 | 21.555 | 23.675 | 22.455 | 1.042 | 0.948 | 0.959 |
| 未恢复到 bb8a72c | o6m | qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=1 M=256 | 24.756 | 22.787 | 26.006 | 24.043 | 1.055 | 0.925 | 0.971 |
| 未恢复到 bb8a72c | o3d | qwen3_35a3_dense wo mxfp8 M=96 | 10.669 | 8.803 | 9.454 | 9.453 | 1.074 | 1.000 | 0.886 |
| 未恢复到 bb8a72c | o3d | qwen3_35a3_dense wo mxfp8 M=160 | 11.888 | 9.458 | 10.423 | 10.426 | 1.102 | 1.000 | 0.877 |
| 未恢复到 bb8a72c | o3d | qwen3_35a3_dense wo mxfp8 M=192 | 13.533 | 9.634 | 10.866 | 10.863 | 1.128 | 1.000 | 0.803 |
| 未恢复到 bb8a72c | o3d | qwen3_35a3_dense gdn_out_proj mxfp8 M=96 | 10.677 | 8.797 | 9.453 | 9.456 | 1.075 | 1.000 | 0.886 |
| 未恢复到 bb8a72c | o3d | qwen3_35a3_dense gdn_out_proj mxfp8 M=160 | 11.884 | 9.460 | 10.430 | 10.425 | 1.102 | 1.000 | 0.877 |
| 未恢复到 bb8a72c | o3d | qwen3_35a3_dense gdn_out_proj mxfp8 M=192 | 13.511 | 9.635 | 10.865 | 10.876 | 1.129 | 1.001 | 0.805 |
| 未恢复到 bb8a72c | o3d | qwen3_4b wo mxfp8 M=96 | 11.049 | 9.488 | 10.592 | 10.596 | 1.117 | 1.000 | 0.959 |
| 未恢复到 bb8a72c | o3d | qwen3_4b wo mxfp8 M=160 | 14.227 | 10.421 | 12.019 | 12.017 | 1.153 | 1.000 | 0.845 |
| 未恢复到 bb8a72c | o3d | qwen3_4b wo mxfp8 M=192 | 14.230 | 10.591 | 12.327 | 12.335 | 1.165 | 1.001 | 0.867 |
| 未恢复到 bb8a72c | o3d | qwen3_4b down mxfp8 M=96 | 20.528 | 18.960 | 19.748 | 19.782 | 1.043 | 1.002 | 0.964 |
| 未恢复到 bb8a72c | o3d | qwen3_4b down mxfp8 M=160 | 25.029 | 20.547 | 21.636 | 21.642 | 1.053 | 1.000 | 0.865 |
| 未恢复到 bb8a72c | o3d | qwen3_4b down mxfp8 M=192 | 25.590 | 20.715 | 22.098 | 22.102 | 1.067 | 1.000 | 0.864 |
| 未恢复到 bb8a72c | o3d | qwen3_30a3_dense wo mxfp8 M=96 | 10.667 | 8.803 | 9.454 | 9.453 | 1.074 | 1.000 | 0.886 |
| 未恢复到 bb8a72c | o3d | qwen3_30a3_dense wo mxfp8 M=160 | 11.889 | 9.460 | 10.426 | 10.436 | 1.103 | 1.001 | 0.878 |
| 未恢复到 bb8a72c | o3d | qwen3_30a3_dense wo mxfp8 M=192 | 13.510 | 9.633 | 10.865 | 10.868 | 1.128 | 1.000 | 0.804 |
| 未恢复到 bb8a72c | o3m | qwen3_4b_mlp_fwd mlp mxfp8 M=160 | — | 59.778 | 62.205 | 61.868 | 1.035 | 0.995 | — |
| 未恢复到 bb8a72c | o3m | qwen3_4b_mlp_fwd mlp mxfp8 M=192 | — | 63.370 | 66.434 | 66.308 | 1.046 | 0.998 | — |
| 未恢复到 bb8a72c | o3m | qwen3_4b_mlp_fwd mlp mxfp8 M=256 | — | 70.687 | 75.276 | 75.162 | 1.063 | 0.998 | — |

**验收结论**：
1. **不许比 main 慢**：RV（dense / mlp 行 = 7e55023，dense 与分支头逐字节同 kernel、host 改动不涉及 dense，见 o5d；MoE 行 = 分支头 b51d746，o6m）比 main 慢 > 1% 的格子：0 个；各组最大 RV/B0：MoE 1.0019（qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=256（o6m））；dense bsfp8 1.0033（qwen3_35a3_dense shared_gate_up bsfp8 M=160（o3d））；dense mxfp8 1.0036（qwen3_4b wo mxfp8 M=32（o1+o2））；mlp_fwd 1.0042（qwen3_4b_mlp_fwd mlp mxfp8 M=2048（o3m））。
2. **回退格子回到 ≤ bb8a72c × 1.02**：
   - dense mxfp8：没回来的格子全部是 split-K fp32 部分和的格子（wo / gdn_out_proj / down，M = 96–256；§5 第 4 条，按用户要求保留 b0db612 的这项数值改动）。它们 RV/B0 ≈ 1.00，并且全部快于 0.3.0。
   - mlp_fwd：M = 160 / 192 / 256 没回来，没有逐个 kernel 拆分归因；RV 与 main 相同（RV/B0 ≤ 1.00）。
   - dense bsfp8：两个回退格子（R1）回来了。
   - MoE（分支头 b51d746，o6m，四个臂同一会话；D2' 见 §6）：B0 比 bb8a72c 慢 > 3% 的 35 格里，19 格回到 ≤ bb8a72c × 1.02。没回来的 16 格：
     - 11 格是 raw grouped 入口（`fso_mxfp8_grouped` 行）。按范围不改，RV/B0 = 1.00。
     - 5 格是 layer 格子：30a3 ep2 M=2、35a3 ep2 M=1、35a3 padded live=1 的 bucket 32 / 64 / 256。RV/A0 = 1.02–1.06，但都比 main 快 4–11%，也都比 0.3.0 快。
     - 对 0.3.0 > +2% 的 MoE 格子从 11 降到 5，剩下的全是 raw grouped 格子。

#### dense mxfp8（o2：RV / B0 同一组 A-B-B-A；A0 / 030 取自同卡 o1）
| 行 | 030 | A0 (bb8a72c) | B0 (main) | RV (revert) | B0/A0 | RV/A0 | RV/B0 | RV/030 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| qwen3_4b wqkv  M=1 | 11.588 | 11.347 | 11.461 | 11.339 | 1.010 | 0.999 | 0.989 | 0.979 | — |
| qwen3_4b wqkv  M=2 | 11.611 | 11.350 | 11.467 | 11.347 | 1.010 | 1.000 | 0.989 | 0.977 | — |
| qwen3_4b wqkv  M=4 | 11.627 | 11.349 | 11.473 | 11.353 | 1.011 | 1.000 | 0.990 | 0.976 | — |
| qwen3_4b wqkv  M=8 | 11.635 | 11.348 | 11.476 | 11.353 | 1.011 | 1.000 | 0.989 | 0.976 | — |
| qwen3_4b wqkv  M=16 | 11.639 | 11.356 | 11.481 | 11.352 | 1.011 | 1.000 | 0.989 | 0.975 | — |
| qwen3_4b wqkv  M=32 | 11.551 | 11.342 | 11.476 | 11.348 | 1.012 | 1.001 | 0.989 | 0.982 | — |
| qwen3_4b wqkv  M=64 | 11.967 | 11.844 | 11.981 | 11.838 | 1.012 | 1.000 | 0.988 | 0.989 | — |
| qwen3_4b wqkv  M=128 | 13.216 | 14.270 | 12.332 | 12.331 | 0.864 | 0.864 | 1.000 | 0.933 | — |
| qwen3_4b wqkv  M=256 | 18.501 | 18.582 | 18.159 | 18.147 | 0.977 | 0.977 | 0.999 | 0.981 | — |
| qwen3_4b wo  M=1 | 6.923 | 6.678 | 8.040 | 6.726 | 1.204 | 1.007 | 0.837 | 0.972 | 恢复到 ≤ bb8a72c |
| qwen3_4b wo  M=2 | 7.118 | 6.868 | 8.112 | 6.897 | 1.181 | 1.004 | 0.850 | 0.969 | 恢复到 ≤ bb8a72c |
| qwen3_4b wo  M=4 | 7.194 | 6.936 | 8.196 | 6.991 | 1.182 | 1.008 | 0.853 | 0.972 | 恢复到 ≤ bb8a72c |
| qwen3_4b wo  M=8 | 7.495 | 7.372 | 8.627 | 7.369 | 1.170 | 1.000 | 0.854 | 0.983 | 恢复到 ≤ bb8a72c |
| qwen3_4b wo  M=16 | 8.860 | 8.085 | 8.201 | 8.077 | 1.014 | 0.999 | 0.985 | 0.912 | — |
| qwen3_4b wo  M=32 | 8.969 | 9.952 | 9.479 | 9.513 | 0.952 | 0.956 | 1.004 | 1.061 | — |
| qwen3_4b wo  M=64 | 8.990 | 9.792 | 9.904 | 9.913 | 1.012 | 1.012 | 1.001 | 1.103 | — |
| qwen3_4b wo  M=128 | 11.970 | 9.483 | 11.008 | 11.033 | 1.161 | 1.163 | 1.002 | 0.922 | **未恢复** |
| qwen3_4b wo  M=256 | 15.840 | 12.043 | 14.266 | 14.268 | 1.185 | 1.185 | 1.000 | 0.901 | **未恢复** |
| qwen3_4b gate_up  M=1 | 32.744 | 32.386 | 32.447 | 32.387 | 1.002 | 1.000 | 0.998 | 0.989 | — |
| qwen3_4b gate_up  M=2 | 32.697 | 32.384 | 32.422 | 32.383 | 1.001 | 1.000 | 0.999 | 0.990 | — |
| qwen3_4b gate_up  M=4 | 32.729 | 32.385 | 32.422 | 32.382 | 1.001 | 1.000 | 0.999 | 0.989 | — |
| qwen3_4b gate_up  M=8 | 32.738 | 32.374 | 32.445 | 32.393 | 1.002 | 1.001 | 0.998 | 0.989 | — |
| qwen3_4b gate_up  M=16 | 32.783 | 32.392 | 32.430 | 32.385 | 1.001 | 1.000 | 0.999 | 0.988 | — |
| qwen3_4b gate_up  M=32 | 33.027 | 32.799 | 32.798 | 32.808 | 1.000 | 1.000 | 1.000 | 0.993 | — |
| qwen3_4b gate_up  M=64 | 33.461 | 33.027 | 33.206 | 33.023 | 1.005 | 1.000 | 0.994 | 0.987 | — |
| qwen3_4b gate_up  M=128 | 34.861 | 34.163 | 34.151 | 34.120 | 1.000 | 0.999 | 0.999 | 0.979 | — |
| qwen3_4b gate_up  M=256 | 45.984 | 43.598 | 43.014 | 42.974 | 0.987 | 0.986 | 0.999 | 0.935 | — |
| qwen3_4b gate  M=1 | 17.207 | 16.906 | 17.093 | 16.913 | 1.011 | 1.000 | 0.989 | 0.983 | — |
| qwen3_4b gate  M=2 | 17.189 | 16.922 | 17.086 | 16.913 | 1.010 | 0.999 | 0.990 | 0.984 | — |
| qwen3_4b gate  M=4 | 17.243 | 16.911 | 17.084 | 16.900 | 1.010 | 0.999 | 0.989 | 0.980 | — |
| qwen3_4b gate  M=8 | 17.290 | 16.867 | 17.083 | 16.869 | 1.013 | 1.000 | 0.987 | 0.976 | — |
| qwen3_4b gate  M=16 | 17.293 | 16.867 | 17.087 | 16.871 | 1.013 | 1.000 | 0.987 | 0.976 | — |
| qwen3_4b gate  M=32 | 17.365 | 16.889 | 17.090 | 16.916 | 1.012 | 1.002 | 0.990 | 0.974 | — |
| qwen3_4b gate  M=64 | 17.732 | 17.443 | 17.551 | 17.410 | 1.006 | 0.998 | 0.992 | 0.982 | — |
| qwen3_4b gate  M=128 | 18.509 | 18.375 | 17.938 | 17.943 | 0.976 | 0.977 | 1.000 | 0.969 | — |
| qwen3_4b gate  M=256 | 23.425 | 22.828 | 22.380 | 22.376 | 0.980 | 0.980 | 1.000 | 0.955 | — |
| qwen3_4b down  M=1 | 18.917 | 18.195 | 18.270 | 18.184 | 1.004 | 0.999 | 0.995 | 0.961 | — |
| qwen3_4b down  M=2 | 18.930 | 18.203 | 18.281 | 18.207 | 1.004 | 1.000 | 0.996 | 0.962 | — |
| qwen3_4b down  M=4 | 18.916 | 18.202 | 18.275 | 18.189 | 1.004 | 0.999 | 0.995 | 0.962 | — |
| qwen3_4b down  M=8 | 18.915 | 18.208 | 18.277 | 18.178 | 1.004 | 0.998 | 0.995 | 0.961 | — |
| qwen3_4b down  M=16 | 18.913 | 18.226 | 18.337 | 18.205 | 1.006 | 0.999 | 0.993 | 0.963 | — |
| qwen3_4b down  M=32 | 18.915 | 19.244 | 18.436 | 18.443 | 0.958 | 0.958 | 1.000 | 0.975 | — |
| qwen3_4b down  M=64 | 19.270 | 18.921 | 18.910 | 18.921 | 0.999 | 1.000 | 1.001 | 0.982 | — |
| qwen3_4b down  M=128 | 20.747 | 19.069 | 20.069 | 20.075 | 1.052 | 1.053 | 1.000 | 0.968 | **未恢复** |
| qwen3_4b down  M=256 | 25.500 | 23.210 | 24.901 | 24.883 | 1.073 | 1.072 | 0.999 | 0.976 | **未恢复** |
| qwen3_30a3_dense wqkv  M=1 | 8.606 | 6.516 | 7.882 | 6.495 | 1.210 | 0.997 | 0.824 | 0.755 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_dense wqkv  M=2 | 8.597 | 6.648 | 7.967 | 6.647 | 1.198 | 1.000 | 0.834 | 0.773 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_dense wqkv  M=4 | 8.590 | 6.730 | 7.988 | 6.728 | 1.187 | 1.000 | 0.842 | 0.783 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_dense wqkv  M=8 | 8.594 | 6.833 | 8.074 | 6.822 | 1.182 | 0.998 | 0.845 | 0.794 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_dense wqkv  M=16 | 8.599 | 7.095 | 8.957 | 6.983 | 1.262 | 0.984 | 0.780 | 0.812 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_dense wqkv  M=32 | 8.627 | 7.995 | 8.127 | 7.986 | 1.016 | 0.999 | 0.983 | 0.926 | — |
| qwen3_30a3_dense wqkv  M=64 | 8.601 | 7.977 | 8.116 | 7.988 | 1.017 | 1.001 | 0.984 | 0.929 | — |
| qwen3_30a3_dense wqkv  M=128 | 10.704 | 9.402 | 9.559 | 9.393 | 1.017 | 0.999 | 0.983 | 0.878 | — |
| qwen3_30a3_dense wqkv  M=256 | 13.060 | 13.239 | 12.571 | 12.573 | 0.950 | 0.950 | 1.000 | 0.963 | — |
| qwen3_30a3_dense wo  M=1 | 5.886 | 5.691 | 6.833 | 5.719 | 1.201 | 1.005 | 0.837 | 0.972 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_dense wo  M=2 | 5.947 | 5.846 | 6.871 | 5.877 | 1.175 | 1.005 | 0.855 | 0.988 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_dense wo  M=4 | 6.061 | 5.912 | 6.924 | 5.949 | 1.171 | 1.006 | 0.859 | 0.981 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_dense wo  M=8 | 6.240 | 6.144 | 7.244 | 6.157 | 1.179 | 1.002 | 0.850 | 0.987 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_dense wo  M=16 | 7.626 | 7.014 | 8.629 | 7.138 | 1.230 | 1.018 | 0.827 | 0.936 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_dense wo  M=32 | 8.407 | 9.056 | 8.274 | 8.272 | 0.914 | 0.913 | 1.000 | 0.984 | — |
| qwen3_30a3_dense wo  M=64 | 7.971 | 8.835 | 8.555 | 8.554 | 0.968 | 0.968 | 1.000 | 1.073 | — |
| qwen3_30a3_dense wo  M=128 | 11.010 | 8.797 | 9.490 | 9.488 | 1.079 | 1.079 | 1.000 | 0.862 | **未恢复** |
| qwen3_30a3_dense wo  M=256 | 14.282 | 10.981 | 12.616 | 12.623 | 1.149 | 1.150 | 1.001 | 0.884 | **未恢复** |
| qwen3_35a3_dense wqkv_gated  M=1 | 13.442 | 13.043 | 13.214 | 13.043 | 1.013 | 1.000 | 0.987 | 0.970 | — |
| qwen3_35a3_dense wqkv_gated  M=2 | 13.429 | 13.048 | 13.225 | 13.045 | 1.014 | 1.000 | 0.986 | 0.971 | — |
| qwen3_35a3_dense wqkv_gated  M=4 | 13.429 | 13.042 | 13.211 | 13.044 | 1.013 | 1.000 | 0.987 | 0.971 | — |
| qwen3_35a3_dense wqkv_gated  M=8 | 13.442 | 13.046 | 13.206 | 13.044 | 1.012 | 1.000 | 0.988 | 0.970 | — |
| qwen3_35a3_dense wqkv_gated  M=16 | 13.484 | 13.051 | 13.228 | 13.051 | 1.014 | 1.000 | 0.987 | 0.968 | — |
| qwen3_35a3_dense wqkv_gated  M=32 | 13.796 | 13.063 | 13.233 | 13.070 | 1.013 | 1.000 | 0.988 | 0.947 | — |
| qwen3_35a3_dense wqkv_gated  M=64 | 13.801 | 13.254 | 13.413 | 13.255 | 1.012 | 1.000 | 0.988 | 0.960 | — |
| qwen3_35a3_dense wqkv_gated  M=128 | 14.000 | 14.032 | 13.831 | 13.818 | 0.986 | 0.985 | 0.999 | 0.987 | — |
| qwen3_35a3_dense wqkv_gated  M=256 | 18.574 | 18.062 | 17.537 | 17.557 | 0.971 | 0.972 | 1.001 | 0.945 | — |
| qwen3_35a3_dense wo  M=1 | 5.883 | 5.679 | 6.828 | 5.721 | 1.202 | 1.008 | 0.838 | 0.972 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense wo  M=2 | 5.955 | 5.848 | 6.860 | 5.878 | 1.173 | 1.005 | 0.857 | 0.987 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense wo  M=4 | 6.062 | 5.907 | 6.920 | 5.955 | 1.171 | 1.008 | 0.861 | 0.982 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense wo  M=8 | 6.249 | 6.142 | 7.247 | 6.156 | 1.180 | 1.002 | 0.849 | 0.985 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense wo  M=16 | 7.630 | 7.034 | 8.624 | 7.137 | 1.226 | 1.015 | 0.828 | 0.935 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense wo  M=32 | 8.427 | 9.047 | 8.265 | 8.273 | 0.914 | 0.914 | 1.001 | 0.982 | — |
| qwen3_35a3_dense wo  M=64 | 7.971 | 8.834 | 8.550 | 8.570 | 0.968 | 0.970 | 1.002 | 1.075 | — |
| qwen3_35a3_dense wo  M=128 | 11.012 | 8.791 | 9.491 | 9.493 | 1.080 | 1.080 | 1.000 | 0.862 | **未恢复** |
| qwen3_35a3_dense wo  M=256 | 14.293 | 10.983 | 12.628 | 12.624 | 1.150 | 1.149 | 1.000 | 0.883 | **未恢复** |
| qwen3_35a3_dense gdn_in_proj  M=1 | 17.427 | 16.928 | 17.062 | 16.928 | 1.008 | 1.000 | 0.992 | 0.971 | — |
| qwen3_35a3_dense gdn_in_proj  M=2 | 17.431 | 16.947 | 17.122 | 16.951 | 1.010 | 1.000 | 0.990 | 0.972 | — |
| qwen3_35a3_dense gdn_in_proj  M=4 | 17.422 | 16.939 | 17.111 | 16.940 | 1.010 | 1.000 | 0.990 | 0.972 | — |
| qwen3_35a3_dense gdn_in_proj  M=8 | 17.444 | 16.942 | 17.142 | 16.947 | 1.012 | 1.000 | 0.989 | 0.972 | — |
| qwen3_35a3_dense gdn_in_proj  M=16 | 17.437 | 17.028 | 17.156 | 17.003 | 1.008 | 0.999 | 0.991 | 0.975 | — |
| qwen3_35a3_dense gdn_in_proj  M=32 | 17.740 | 17.173 | 18.241 | 17.177 | 1.062 | 1.000 | 0.942 | 0.968 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense gdn_in_proj  M=64 | 17.709 | 17.494 | 18.709 | 17.491 | 1.069 | 1.000 | 0.935 | 0.988 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense gdn_in_proj  M=128 | 18.944 | 18.212 | 18.238 | 18.234 | 1.001 | 1.001 | 1.000 | 0.963 | — |
| qwen3_35a3_dense gdn_in_proj  M=256 | 29.785 | 30.243 | 25.946 | 25.952 | 0.858 | 0.858 | 1.000 | 0.871 | — |
| qwen3_35a3_dense gdn_out_proj  M=1 | 5.885 | 5.685 | 6.832 | 5.716 | 1.202 | 1.005 | 0.837 | 0.971 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense gdn_out_proj  M=2 | 5.949 | 5.845 | 6.870 | 5.875 | 1.175 | 1.005 | 0.855 | 0.988 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense gdn_out_proj  M=4 | 6.062 | 5.909 | 6.922 | 5.945 | 1.171 | 1.006 | 0.859 | 0.981 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense gdn_out_proj  M=8 | 6.250 | 6.145 | 7.247 | 6.159 | 1.179 | 1.002 | 0.850 | 0.986 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense gdn_out_proj  M=16 | 7.625 | 7.020 | 8.632 | 7.133 | 1.230 | 1.016 | 0.826 | 0.936 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense gdn_out_proj  M=32 | 8.414 | 9.054 | 8.271 | 8.274 | 0.914 | 0.914 | 1.000 | 0.983 | — |
| qwen3_35a3_dense gdn_out_proj  M=64 | 7.969 | 8.831 | 8.552 | 8.553 | 0.968 | 0.969 | 1.000 | 1.073 | — |
| qwen3_35a3_dense gdn_out_proj  M=128 | 11.012 | 8.780 | 9.513 | 9.504 | 1.083 | 1.082 | 0.999 | 0.863 | **未恢复** |
| qwen3_35a3_dense gdn_out_proj  M=256 | 14.295 | 10.987 | 12.624 | 12.627 | 1.149 | 1.149 | 1.000 | 0.883 | **未恢复** |
| qwen3_35a3_dense shared_gate_up  M=1 | 1.761 | 1.513 | 2.577 | 1.517 | 1.703 | 1.002 | 0.588 | 0.861 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_gate_up  M=2 | 1.751 | 1.542 | 2.633 | 1.547 | 1.707 | 1.003 | 0.587 | 0.883 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_gate_up  M=4 | 1.774 | 1.582 | 2.655 | 1.587 | 1.678 | 1.003 | 0.598 | 0.894 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_gate_up  M=8 | 1.922 | 1.641 | 2.703 | 1.643 | 1.647 | 1.001 | 0.608 | 0.855 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_gate_up  M=16 | 2.392 | 2.144 | 3.798 | 2.135 | 1.771 | 0.996 | 0.562 | 0.893 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_gate_up  M=32 | 3.448 | 3.307 | 4.181 | 3.325 | 1.264 | 1.005 | 0.795 | 0.964 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_gate_up  M=64 | 4.693 | 4.624 | 5.938 | 4.704 | 1.284 | 1.017 | 0.792 | 1.002 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_gate_up  M=128 | 4.649 | 4.589 | 4.852 | 4.576 | 1.057 | 0.997 | 0.943 | 0.984 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_gate_up  M=256 | 5.691 | 5.649 | 5.872 | 5.654 | 1.039 | 1.001 | 0.963 | 0.993 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=1 | 1.452 | 1.270 | 1.895 | 1.264 | 1.492 | 0.995 | 0.667 | 0.870 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=2 | 1.452 | 1.270 | 1.896 | 1.270 | 1.493 | 1.000 | 0.670 | 0.874 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=4 | 1.477 | 1.291 | 1.899 | 1.286 | 1.471 | 0.997 | 0.677 | 0.871 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=8 | 1.515 | 1.304 | 1.900 | 1.302 | 1.457 | 0.998 | 0.685 | 0.859 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=16 | 1.682 | 1.774 | 2.205 | 1.772 | 1.243 | 0.999 | 0.804 | 1.054 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=32 | 2.130 | 1.822 | 2.653 | 1.824 | 1.456 | 1.001 | 0.688 | 0.856 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=64 | 2.702 | 2.763 | 3.518 | 2.751 | 1.273 | 0.996 | 0.782 | 1.018 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=128 | 2.960 | 2.430 | 2.699 | 2.426 | 1.111 | 0.998 | 0.899 | 0.820 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=256 | 3.467 | 2.839 | 3.147 | 2.842 | 1.108 | 1.001 | 0.903 | 0.820 | 恢复到 ≤ bb8a72c |

#### dense mxfp8，M = 96 / 160 / 192（o3d：030 / A0 / B0 / RV 同一组 A-B-..-B-A）
| 行 | 030 | A0 (bb8a72c) | B0 (main) | RV (revert) | B0/A0 | RV/A0 | RV/B0 | RV/030 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| qwen3_35a3_dense wqkv_gated  M=96 | 13.871 | 15.874 | 13.811 | 13.799 | 0.870 | 0.869 | 0.999 | 0.995 | — |
| qwen3_35a3_dense wqkv_gated  M=160 | 16.230 | 17.840 | 15.152 | 15.170 | 0.849 | 0.850 | 1.001 | 0.935 | — |
| qwen3_35a3_dense wqkv_gated  M=192 | 15.860 | 17.861 | 15.155 | 15.155 | 0.849 | 0.849 | 1.000 | 0.956 | — |
| qwen3_35a3_dense wo  M=96 | 10.669 | 8.803 | 9.454 | 9.453 | 1.074 | 1.074 | 1.000 | 0.886 | **未恢复** |
| qwen3_35a3_dense wo  M=160 | 11.888 | 9.458 | 10.423 | 10.426 | 1.102 | 1.102 | 1.000 | 0.877 | **未恢复** |
| qwen3_35a3_dense wo  M=192 | 13.533 | 9.634 | 10.866 | 10.863 | 1.128 | 1.128 | 1.000 | 0.803 | **未恢复** |
| qwen3_35a3_dense gdn_in_proj  M=96 | 18.331 | 18.216 | 17.824 | 17.822 | 0.978 | 0.978 | 1.000 | 0.972 | — |
| qwen3_35a3_dense gdn_in_proj  M=160 | 19.844 | 19.194 | 19.352 | 19.362 | 1.008 | 1.009 | 1.001 | 0.976 | — |
| qwen3_35a3_dense gdn_in_proj  M=192 | 24.685 | 26.963 | 25.691 | 25.719 | 0.953 | 0.954 | 1.001 | 1.042 | — |
| qwen3_35a3_dense gdn_out_proj  M=96 | 10.677 | 8.797 | 9.453 | 9.456 | 1.075 | 1.075 | 1.000 | 0.886 | **未恢复** |
| qwen3_35a3_dense gdn_out_proj  M=160 | 11.884 | 9.460 | 10.430 | 10.425 | 1.103 | 1.102 | 1.000 | 0.877 | **未恢复** |
| qwen3_35a3_dense gdn_out_proj  M=192 | 13.511 | 9.635 | 10.865 | 10.876 | 1.128 | 1.129 | 1.001 | 0.805 | **未恢复** |
| qwen3_35a3_dense shared_gate_up  M=96 | 4.632 | 4.587 | 4.869 | 4.580 | 1.061 | 0.998 | 0.941 | 0.989 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_gate_up  M=160 | 4.755 | 4.585 | 4.877 | 4.594 | 1.064 | 1.002 | 0.942 | 0.966 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_gate_up  M=192 | 5.773 | 4.776 | 5.046 | 4.777 | 1.057 | 1.000 | 0.947 | 0.827 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=96 | 2.860 | 2.247 | 2.540 | 2.246 | 1.130 | 0.999 | 0.884 | 0.785 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=160 | 3.098 | 2.846 | 3.128 | 2.846 | 1.099 | 1.000 | 0.910 | 0.918 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_dense shared_down  M=192 | 3.471 | 2.708 | 3.018 | 2.715 | 1.114 | 1.002 | 0.899 | 0.782 | 恢复到 ≤ bb8a72c |
| qwen3_4b wqkv  M=96 | 12.582 | 12.332 | 12.008 | 12.012 | 0.974 | 0.974 | 1.000 | 0.955 | — |
| qwen3_4b wqkv  M=160 | 15.265 | 14.739 | 14.258 | 14.270 | 0.967 | 0.968 | 1.001 | 0.935 | — |
| qwen3_4b wqkv  M=192 | 15.298 | 14.737 | 14.209 | 14.226 | 0.964 | 0.965 | 1.001 | 0.930 | — |
| qwen3_4b wo  M=96 | 11.049 | 9.488 | 10.592 | 10.596 | 1.116 | 1.117 | 1.000 | 0.959 | **未恢复** |
| qwen3_4b wo  M=160 | 14.227 | 10.421 | 12.019 | 12.017 | 1.153 | 1.153 | 1.000 | 0.845 | **未恢复** |
| qwen3_4b wo  M=192 | 14.230 | 10.591 | 12.327 | 12.335 | 1.164 | 1.165 | 1.001 | 0.867 | **未恢复** |
| qwen3_4b gate_up  M=96 | 34.035 | 34.111 | 33.665 | 33.685 | 0.987 | 0.988 | 1.001 | 0.990 | — |
| qwen3_4b gate_up  M=160 | 35.762 | 35.448 | 35.527 | 35.519 | 1.002 | 1.002 | 1.000 | 0.993 | — |
| qwen3_4b gate_up  M=192 | 39.957 | 38.959 | 38.958 | 38.946 | 1.000 | 1.000 | 1.000 | 0.975 | — |
| qwen3_4b gate  M=96 | 18.492 | 20.700 | 17.802 | 17.822 | 0.860 | 0.861 | 1.001 | 0.964 | — |
| qwen3_4b gate  M=160 | 20.041 | 22.491 | 19.596 | 19.606 | 0.871 | 0.872 | 1.001 | 0.978 | — |
| qwen3_4b gate  M=192 | 20.112 | 22.335 | 19.698 | 19.696 | 0.882 | 0.882 | 1.000 | 0.979 | — |
| qwen3_4b down  M=96 | 20.528 | 18.960 | 19.748 | 19.782 | 1.042 | 1.043 | 1.002 | 0.964 | **未恢复** |
| qwen3_4b down  M=160 | 25.029 | 20.547 | 21.636 | 21.642 | 1.053 | 1.053 | 1.000 | 0.865 | **未恢复** |
| qwen3_4b down  M=192 | 25.590 | 20.715 | 22.098 | 22.102 | 1.067 | 1.067 | 1.000 | 0.864 | **未恢复** |
| qwen3_30a3_dense wqkv  M=96 | 9.718 | 9.412 | 8.711 | 8.717 | 0.926 | 0.926 | 1.001 | 0.897 | — |
| qwen3_30a3_dense wqkv  M=160 | 11.776 | 13.349 | 10.284 | 10.293 | 0.770 | 0.771 | 1.001 | 0.874 | — |
| qwen3_30a3_dense wqkv  M=192 | 11.738 | 13.263 | 10.192 | 10.193 | 0.768 | 0.768 | 1.000 | 0.868 | — |
| qwen3_30a3_dense wo  M=96 | 10.667 | 8.803 | 9.454 | 9.453 | 1.074 | 1.074 | 1.000 | 0.886 | **未恢复** |
| qwen3_30a3_dense wo  M=160 | 11.889 | 9.460 | 10.426 | 10.436 | 1.102 | 1.103 | 1.001 | 0.878 | **未恢复** |
| qwen3_30a3_dense wo  M=192 | 13.510 | 9.633 | 10.865 | 10.868 | 1.128 | 1.128 | 1.000 | 0.804 | **未恢复** |

#### bsfp8 M ≤ 16（R1 与 16x64 规则的其他形状）
| 行 | 030 | A0 (bb8a72c) | B0 (main) | RV (revert) | B0/A0 | RV/A0 | RV/B0 | RV/030 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| qwen3_4b wqkv  M=1 | 12.891 | 12.534 | 11.474 | 11.474 | 0.915 | 0.915 | 1.000 | 0.890 | — |
| qwen3_4b wqkv  M=2 | 12.792 | 12.613 | 11.454 | 11.458 | 0.908 | 0.908 | 1.000 | 0.896 | — |
| qwen3_4b wqkv  M=4 | 12.863 | 12.617 | 11.485 | 11.488 | 0.910 | 0.910 | 1.000 | 0.893 | — |
| qwen3_4b wqkv  M=8 | 12.932 | 12.633 | 11.472 | 11.470 | 0.908 | 0.908 | 1.000 | 0.887 | — |
| qwen3_4b wqkv  M=16 | 12.925 | 12.726 | 11.500 | 11.494 | 0.904 | 0.903 | 1.000 | 0.889 | — |
| qwen3_4b wo  M=1 | 11.065 | 9.923 | 8.302 | 8.302 | 0.837 | 0.837 | 1.000 | 0.750 | — |
| qwen3_4b wo  M=2 | 11.069 | 9.925 | 8.301 | 8.300 | 0.836 | 0.836 | 1.000 | 0.750 | — |
| qwen3_4b wo  M=4 | 11.509 | 10.009 | 8.306 | 8.310 | 0.830 | 0.830 | 1.000 | 0.722 | — |
| qwen3_4b wo  M=8 | 10.086 | 10.140 | 8.287 | 8.288 | 0.817 | 0.817 | 1.000 | 0.822 | — |
| qwen3_4b wo  M=16 | 10.727 | 10.501 | 8.336 | 8.327 | 0.794 | 0.793 | 0.999 | 0.776 | — |
| qwen3_4b down  M=1 | 18.738 | 18.644 | 19.351 | 17.782 | 1.038 | 0.954 | 0.919 | 0.949 | 恢复到 ≤ bb8a72c |
| qwen3_4b down  M=2 | 18.710 | 18.692 | 19.336 | 17.978 | 1.034 | 0.962 | 0.930 | 0.961 | 恢复到 ≤ bb8a72c |
| qwen3_4b down  M=4 | 18.695 | 18.806 | 19.334 | 17.862 | 1.028 | 0.950 | 0.924 | 0.955 | — |
| qwen3_4b down  M=8 | 18.722 | 18.896 | 19.377 | 17.822 | 1.025 | 0.943 | 0.920 | 0.952 | — |
| qwen3_4b down  M=16 | 18.712 | 18.923 | 19.378 | 17.795 | 1.024 | 0.940 | 0.918 | 0.951 | — |
| qwen3_30a3_dense wqkv  M=1 | 8.930 | 9.453 | 7.885 | 7.894 | 0.834 | 0.835 | 1.001 | 0.884 | — |
| qwen3_30a3_dense wqkv  M=2 | 8.985 | 9.454 | 7.889 | 7.894 | 0.834 | 0.835 | 1.001 | 0.879 | — |
| qwen3_30a3_dense wqkv  M=4 | 8.862 | 9.458 | 7.893 | 7.892 | 0.835 | 0.834 | 1.000 | 0.891 | — |
| qwen3_30a3_dense wqkv  M=8 | 8.883 | 9.780 | 7.880 | 7.874 | 0.806 | 0.805 | 0.999 | 0.886 | — |
| qwen3_30a3_dense wqkv  M=16 | 8.829 | 9.769 | 8.194 | 8.198 | 0.839 | 0.839 | 1.000 | 0.929 | — |
| qwen3_30a3_dense wo  M=1 | 10.204 | 8.749 | 7.346 | 7.344 | 0.840 | 0.839 | 1.000 | 0.720 | — |
| qwen3_30a3_dense wo  M=2 | 10.429 | 8.812 | 7.340 | 7.349 | 0.833 | 0.834 | 1.001 | 0.705 | — |
| qwen3_30a3_dense wo  M=4 | 10.515 | 8.844 | 7.352 | 7.358 | 0.831 | 0.832 | 1.001 | 0.700 | — |
| qwen3_30a3_dense wo  M=8 | 10.028 | 8.951 | 7.333 | 7.342 | 0.819 | 0.820 | 1.001 | 0.732 | — |
| qwen3_30a3_dense wo  M=16 | 10.259 | 8.994 | 7.380 | 7.383 | 0.821 | 0.821 | 1.000 | 0.720 | — |
| qwen3_35a3_dense wo  M=1 | 10.189 | 8.743 | 7.334 | 7.342 | 0.839 | 0.840 | 1.001 | 0.721 | — |
| qwen3_35a3_dense wo  M=2 | 10.419 | 8.823 | 7.336 | 7.342 | 0.831 | 0.832 | 1.001 | 0.705 | — |
| qwen3_35a3_dense wo  M=4 | 10.518 | 8.842 | 7.348 | 7.356 | 0.831 | 0.832 | 1.001 | 0.699 | — |
| qwen3_35a3_dense wo  M=8 | 9.977 | 8.951 | 7.333 | 7.351 | 0.819 | 0.821 | 1.002 | 0.737 | — |
| qwen3_35a3_dense wo  M=16 | 10.262 | 8.999 | 7.366 | 7.372 | 0.819 | 0.819 | 1.001 | 0.718 | — |
| qwen3_35a3_dense gdn_out_proj  M=1 | 10.200 | 8.740 | 7.334 | 7.341 | 0.839 | 0.840 | 1.001 | 0.720 | — |
| qwen3_35a3_dense gdn_out_proj  M=2 | 10.424 | 8.813 | 7.341 | 7.352 | 0.833 | 0.834 | 1.002 | 0.705 | — |
| qwen3_35a3_dense gdn_out_proj  M=4 | 10.527 | 8.836 | 7.348 | 7.362 | 0.832 | 0.833 | 1.002 | 0.699 | — |
| qwen3_35a3_dense gdn_out_proj  M=8 | 10.044 | 8.944 | 7.325 | 7.347 | 0.819 | 0.821 | 1.003 | 0.731 | — |
| qwen3_35a3_dense gdn_out_proj  M=16 | 10.280 | 8.992 | 7.376 | 7.376 | 0.820 | 0.820 | 1.000 | 0.718 | — |
| qwen3_35a3_dense shared_gate_up  M=1 | 6.336 | 4.824 | 4.050 | 4.051 | 0.839 | 0.840 | 1.000 | 0.639 | — |
| qwen3_35a3_dense shared_gate_up  M=2 | 6.295 | 4.950 | 4.051 | 4.049 | 0.818 | 0.818 | 1.000 | 0.643 | — |
| qwen3_35a3_dense shared_gate_up  M=4 | 6.287 | 5.009 | 4.046 | 4.059 | 0.808 | 0.810 | 1.003 | 0.646 | — |
| qwen3_35a3_dense shared_gate_up  M=8 | 6.237 | 5.080 | 4.047 | 4.047 | 0.797 | 0.797 | 1.000 | 0.649 | — |
| qwen3_35a3_dense shared_gate_up  M=16 | 6.206 | 5.216 | 4.077 | 4.078 | 0.782 | 0.782 | 1.000 | 0.657 | — |
| qwen3_35a3_dense shared_down  M=1 | 3.196 | 3.521 | 2.421 | 2.420 | 0.688 | 0.687 | 1.000 | 0.757 | — |
| qwen3_35a3_dense shared_down  M=2 | 3.208 | 3.519 | 2.399 | 2.399 | 0.682 | 0.682 | 1.000 | 0.748 | — |
| qwen3_35a3_dense shared_down  M=4 | 3.209 | 3.517 | 2.381 | 2.382 | 0.677 | 0.677 | 1.000 | 0.742 | — |
| qwen3_35a3_dense shared_down  M=8 | 3.214 | 3.519 | 2.397 | 2.396 | 0.681 | 0.681 | 0.999 | 0.745 | — |
| qwen3_35a3_dense shared_down  M=16 | 3.235 | 3.555 | 2.439 | 2.439 | 0.686 | 0.686 | 1.000 | 0.754 | — |

#### MoE（fso 行；RV 列 = 分支头 RV6 = b51d746，o6m：030 A0 B0 RV6 同一会话正序 + 倒序，只跑 MoE 步骤）
| 行 | 030 | A0 (bb8a72c) | B0 (main) | RV (revert) | B0/A0 | RV/A0 | RV/B0 | RV/030 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=1 | 31.491 | 28.358 | 30.474 | 28.429 | 1.075 | 1.003 | 0.933 | 0.903 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=2 | 47.237 | 42.556 | 45.286 | 42.644 | 1.064 | 1.002 | 0.942 | 0.903 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=4 | 74.349 | 68.331 | 71.614 | 68.468 | 1.048 | 1.002 | 0.956 | 0.921 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=8 | 129.600 | 118.335 | 121.887 | 118.364 | 1.030 | 1.000 | 0.971 | 0.913 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=16 | 213.310 | 195.174 | 198.977 | 195.585 | 1.019 | 1.002 | 0.983 | 0.917 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=32 | 335.064 | 310.525 | 313.983 | 311.170 | 1.011 | 1.002 | 0.991 | 0.929 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=64 | 454.447 | 427.390 | 429.854 | 427.845 | 1.006 | 1.001 | 0.995 | 0.941 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=128 | 518.700 | 486.658 | 489.768 | 486.884 | 1.006 | 1.000 | 0.994 | 0.939 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=256 | 536.682 | 507.919 | 511.950 | 508.087 | 1.008 | 1.000 | 0.992 | 0.947 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=1 | 13.899 | 13.158 | 15.014 | 13.428 | 1.141 | 1.021 | 0.894 | 0.966 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=2 | 23.882 | 22.758 | 24.257 | 23.077 | 1.066 | 1.014 | 0.951 | 0.966 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=4 | 34.933 | 32.787 | 35.343 | 33.033 | 1.078 | 1.007 | 0.935 | 0.946 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=8 | 61.073 | 56.570 | 58.968 | 56.714 | 1.042 | 1.003 | 0.962 | 0.929 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=16 | 101.104 | 92.347 | 94.565 | 92.902 | 1.024 | 1.006 | 0.982 | 0.919 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=32 | 160.420 | 144.665 | 147.866 | 145.095 | 1.022 | 1.003 | 0.981 | 0.904 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=64 | 223.607 | 204.157 | 205.513 | 204.472 | 1.007 | 1.002 | 0.995 | 0.914 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=128 | 252.551 | 230.930 | 234.397 | 231.128 | 1.015 | 1.001 | 0.986 | 0.915 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=256 | 264.824 | 241.060 | 242.838 | 241.315 | 1.007 | 1.001 | 0.994 | 0.911 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=1 | 11.962 | 11.472 | 12.302 | 12.303 | 1.072 | 1.072 | 1.000 | 1.029 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=2 | 22.188 | 20.854 | 22.535 | 22.533 | 1.081 | 1.081 | 1.000 | 1.016 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=4 | 40.597 | 38.645 | 40.062 | 40.055 | 1.037 | 1.036 | 1.000 | 0.987 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=8 | 77.301 | 73.931 | 75.203 | 75.191 | 1.017 | 1.017 | 1.000 | 0.973 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=16 | 132.728 | 125.191 | 126.183 | 126.185 | 1.008 | 1.008 | 1.000 | 0.951 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=32 | 212.605 | 200.560 | 201.404 | 201.544 | 1.004 | 1.005 | 1.001 | 0.948 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=64 | 290.800 | 274.081 | 274.995 | 274.971 | 1.003 | 1.003 | 1.000 | 0.946 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=128 | 331.080 | 311.698 | 313.059 | 313.020 | 1.004 | 1.004 | 1.000 | 0.945 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=256 | 337.794 | 313.628 | 314.986 | 314.957 | 1.004 | 1.004 | 1.000 | 0.932 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=1 | 5.977 | 5.792 | 7.498 | 7.485 | 1.295 | 1.292 | 0.998 | 1.252 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=2 | 11.534 | 10.291 | 12.374 | 12.390 | 1.202 | 1.204 | 1.001 | 1.074 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=4 | 20.647 | 19.197 | 21.161 | 21.134 | 1.102 | 1.101 | 0.999 | 1.024 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=8 | 38.936 | 37.159 | 38.633 | 38.651 | 1.040 | 1.040 | 1.000 | 0.993 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=16 | 67.629 | 65.356 | 65.472 | 65.429 | 1.002 | 1.001 | 0.999 | 0.967 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=32 | 107.620 | 102.560 | 102.547 | 102.612 | 1.000 | 1.001 | 1.001 | 0.953 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=64 | 146.615 | 139.392 | 139.457 | 139.438 | 1.000 | 1.000 | 1.000 | 0.951 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=128 | 167.848 | 158.485 | 158.658 | 158.717 | 1.001 | 1.001 | 1.000 | 0.946 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=256 | 172.450 | 159.812 | 159.861 | 159.886 | 1.000 | 1.000 | 1.000 | 0.927 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=1 | 21.766 | 21.520 | 23.528 | 21.874 | 1.093 | 1.016 | 0.930 | 1.005 | 恢复到 ≤ bb8a72c |
| qwen3_35a3 fso_mxfp8_layer:layer  M=2 | 37.693 | 36.026 | 38.438 | 36.421 | 1.067 | 1.011 | 0.948 | 0.966 | 恢复到 ≤ bb8a72c |
| qwen3_35a3 fso_mxfp8_layer:layer  M=4 | 64.480 | 61.453 | 64.194 | 61.679 | 1.045 | 1.004 | 0.961 | 0.957 | 恢复到 ≤ bb8a72c |
| qwen3_35a3 fso_mxfp8_layer:layer  M=8 | 119.493 | 112.052 | 114.267 | 111.776 | 1.020 | 0.998 | 0.978 | 0.935 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=16 | 202.455 | 187.290 | 190.673 | 187.492 | 1.018 | 1.001 | 0.983 | 0.926 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=32 | 322.554 | 301.658 | 304.071 | 301.783 | 1.008 | 1.000 | 0.992 | 0.936 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=64 | 441.741 | 415.992 | 417.995 | 416.332 | 1.005 | 1.001 | 0.996 | 0.942 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=128 | 504.579 | 473.949 | 476.711 | 474.271 | 1.006 | 1.001 | 0.995 | 0.940 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=256 | 519.791 | 490.503 | 493.583 | 490.645 | 1.006 | 1.000 | 0.994 | 0.944 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=1 | 27.603 | 24.686 | 27.013 | 24.869 | 1.094 | 1.007 | 0.921 | 0.901 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=2 | 23.683 | 22.654 | 24.168 | 23.217 | 1.067 | 1.025 | 0.961 | 0.980 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=4 | 64.369 | 58.583 | 60.801 | 58.799 | 1.038 | 1.004 | 0.967 | 0.913 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=8 | 90.606 | 85.455 | 88.834 | 85.884 | 1.040 | 1.005 | 0.967 | 0.948 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=16 | 117.247 | 106.563 | 109.858 | 106.659 | 1.031 | 1.001 | 0.971 | 0.910 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=32 | 164.596 | 150.028 | 153.720 | 150.397 | 1.025 | 1.002 | 0.978 | 0.914 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=64 | 191.725 | 175.431 | 178.275 | 175.837 | 1.016 | 1.002 | 0.986 | 0.917 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=128 | 198.625 | 179.755 | 182.875 | 180.079 | 1.017 | 1.002 | 0.985 | 0.907 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=256 | 202.073 | 199.950 | 200.295 | 200.672 | 1.002 | 1.004 | 1.002 | 0.993 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=1 | 17.226 | 16.186 | 17.185 | 17.183 | 1.062 | 1.062 | 1.000 | 0.997 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=2 | 33.819 | 31.842 | 32.346 | 32.368 | 1.016 | 1.017 | 1.001 | 0.957 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=4 | 55.572 | 53.290 | 54.656 | 54.676 | 1.026 | 1.026 | 1.000 | 0.984 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=8 | 94.222 | 89.154 | 90.276 | 90.250 | 1.013 | 1.012 | 1.000 | 0.958 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=16 | 161.933 | 153.657 | 154.678 | 154.658 | 1.007 | 1.007 | 1.000 | 0.955 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=32 | 208.529 | 197.627 | 198.538 | 198.544 | 1.005 | 1.005 | 1.000 | 0.952 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=64 | 245.790 | 232.514 | 233.564 | 233.506 | 1.005 | 1.004 | 1.000 | 0.950 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=128 | 253.033 | 239.808 | 240.361 | 240.412 | 1.002 | 1.003 | 1.000 | 0.950 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=256 | 255.772 | 240.958 | 241.621 | 241.637 | 1.003 | 1.003 | 1.000 | 0.945 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=1 | 9.345 | 7.685 | 9.501 | 9.497 | 1.236 | 1.236 | 1.000 | 1.016 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=2 | 16.508 | 15.628 | 16.928 | 16.921 | 1.083 | 1.083 | 1.000 | 1.025 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=4 | 28.712 | 27.119 | 28.382 | 28.392 | 1.047 | 1.047 | 1.000 | 0.989 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=8 | 47.724 | 45.294 | 46.211 | 46.211 | 1.020 | 1.020 | 1.000 | 0.968 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=16 | 81.976 | 78.038 | 78.991 | 79.021 | 1.012 | 1.013 | 1.000 | 0.964 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=32 | 105.642 | 99.660 | 100.629 | 100.638 | 1.010 | 1.010 | 1.000 | 0.953 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=64 | 124.923 | 117.517 | 118.239 | 118.232 | 1.006 | 1.006 | 1.000 | 0.946 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=128 | 128.964 | 121.048 | 121.818 | 121.839 | 1.006 | 1.007 | 1.000 | 0.945 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=256 | 132.252 | 121.354 | 122.022 | 122.022 | 1.006 | 1.006 | 1.000 | 0.923 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=1 | 29.839 | 28.355 | 30.192 | 28.362 | 1.065 | 1.000 | 0.939 | 0.950 | 恢复到 ≤ bb8a72c |
| qwen3_30a3 fso_mxfp8_layer:layer  M=2 | 53.607 | 50.708 | 52.039 | 51.247 | 1.026 | 1.011 | 0.985 | 0.956 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=4 | 86.768 | 81.839 | 85.177 | 82.091 | 1.041 | 1.003 | 0.964 | 0.946 | 恢复到 ≤ bb8a72c |
| qwen3_30a3 fso_mxfp8_layer:layer  M=8 | 143.579 | 135.305 | 137.769 | 135.698 | 1.018 | 1.003 | 0.985 | 0.945 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=16 | 245.302 | 227.936 | 231.535 | 228.497 | 1.016 | 1.002 | 0.987 | 0.931 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=32 | 316.856 | 297.082 | 299.320 | 297.152 | 1.008 | 1.000 | 0.993 | 0.938 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=64 | 373.446 | 351.230 | 354.540 | 351.900 | 1.009 | 1.002 | 0.993 | 0.942 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=128 | 386.721 | 364.549 | 366.501 | 365.210 | 1.005 | 1.002 | 0.996 | 0.944 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=256 | 394.292 | 387.224 | 387.979 | 387.936 | 1.002 | 1.002 | 1.000 | 0.984 | — |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=8,live=1 M=8 | 22.299 | 21.263 | 23.315 | 21.595 | 1.097 | 1.016 | 0.926 | 0.968 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=32,live=1 M=32 | 22.947 | 21.438 | 23.610 | 21.956 | 1.101 | 1.024 | 0.930 | 0.957 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=64,live=1 M=64 | 23.423 | 21.555 | 23.675 | 22.455 | 1.098 | 1.042 | 0.948 | 0.959 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=64,live=16 M=64 | 203.842 | 188.184 | 191.464 | 188.770 | 1.017 | 1.003 | 0.986 | 0.926 | — |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=128,live=1 M=128 | 24.904 | 22.468 | 23.821 | 22.660 | 1.060 | 1.009 | 0.951 | 0.910 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=1 M=256 | 24.756 | 22.787 | 26.006 | 24.043 | 1.141 | 1.055 | 0.925 | 0.971 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=8 M=256 | 123.137 | 114.072 | 118.500 | 114.769 | 1.039 | 1.006 | 0.969 | 0.932 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=64 M=256 | 442.494 | 415.844 | 419.878 | 416.188 | 1.010 | 1.001 | 0.991 | 0.941 | — |

#### 为什么 e763f94 去掉 `quantize_1x32_grouped_gather` 的触发
- 7e55023 在 o2 上有一格比 main 慢：qwen3_30a3_ep2 layer M=1，×1.029。o1 里同一组触发的原型 pS 也是这个数；ep2 M=256 还有 ×1.016。
- 为了定位，在 7e55023 上分别去掉单个触发，做了几个变体（`~/fso-work/opt/specs/T5_measure/make_rv_variants.py`），用官方 MoE bench 原样测，同卡，正序 + 倒序，每臂一次 gpulock（`T5_measure/probe_moe_rv/`）：
  - vC：去掉 `moe_combine` 的触发；
  - vG：去掉 `quantize_1x32_grouped_gather` 的触发；
  - vS：去掉 `silu_chunk_mul_quantize_1x32_grouped` 的触发；
  - vN：三个都去掉。
- 结果：
  - 慢的原因只在 gather 的触发上，vG 的 ep2 M=1 是 ×0.997、M=256 是 ×0.999；
  - combine 和 silu grouped 的触发在这些格子上几乎没有影响（vC、vS ≈ RV）；
  - 去掉 gather 的触发，会让其他 MoE layer 小 M 格子回吐 ≤ 2.5% 的收益。
- 按"不许比 main 慢"取 vG。e763f94 的 .so 与 vG 逐字节相同。

| row | B0 | RV | vC | vG | vS | vN | RV/B0 | vC/B0 | vG/B0 | vS/B0 | vN/B0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ep2_30 layer layer M=1 | 27.049 | 27.851 | 27.908 | 26.970 | 27.879 | 27.009 | 1.030 | 1.032 | 0.997 | 1.031 | 0.999 |
| ep2_30 layer layer M=2 | 24.211 | 24.099 | 24.089 | 24.155 | 24.092 | 24.197 | 0.995 | 0.995 | 0.998 | 0.995 | 0.999 |
| ep2_30 layer layer M=4 | 60.790 | 60.252 | 60.231 | 60.806 | 60.192 | 60.757 | 0.991 | 0.991 | 1.000 | 0.990 | 0.999 |
| ep2_30 layer layer M=8 | 88.821 | 88.133 | 88.158 | 88.732 | 88.114 | 88.849 | 0.992 | 0.993 | 0.999 | 0.992 | 1.000 |
| ep2_30 layer layer M=16 | 109.862 | 109.767 | 109.718 | 109.857 | 109.726 | 109.957 | 0.999 | 0.999 | 1.000 | 0.999 | 1.001 |
| ep2_30 layer layer M=256 | 200.277 | 203.396 | 203.674 | 200.087 | 203.579 | 200.299 | 1.016 | 1.017 | 0.999 | 1.016 | 1.000 |
| ep2_35 layer layer M=1 | 15.018 | 14.605 | 14.661 | 14.990 | 14.602 | 15.021 | 0.972 | 0.976 | 0.998 | 0.972 | 1.000 |
| ep2_35 layer layer M=2 | 24.244 | 24.022 | 24.083 | 24.246 | 24.045 | 24.245 | 0.991 | 0.993 | 1.000 | 0.992 | 1.000 |
| ep2_35 layer layer M=4 | 35.373 | 35.149 | 35.249 | 35.319 | 35.121 | 35.406 | 0.994 | 0.996 | 0.998 | 0.993 | 1.001 |
| fso30 grouped gate_up M=1 | 17.174 | 17.179 | 17.178 | 17.190 | 17.177 | 17.180 | 1.000 | 1.000 | 1.001 | 1.000 | 1.000 |
| fso30 grouped gate_up M=2 | 32.358 | 32.393 | 32.373 | 32.371 | 32.364 | 32.361 | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 |
| fso30 grouped down M=1 | 9.491 | 9.505 | 9.494 | 9.515 | 9.492 | 9.505 | 1.001 | 1.000 | 1.002 | 1.000 | 1.001 |
| fso30 grouped down M=2 | 16.927 | 16.919 | 16.925 | 16.917 | 16.922 | 16.921 | 0.999 | 1.000 | 0.999 | 1.000 | 1.000 |
| fso30 layer layer M=1 | 30.145 | 29.875 | 29.907 | 30.120 | 29.820 | 30.222 | 0.991 | 0.992 | 0.999 | 0.989 | 1.003 |
| fso30 layer layer M=2 | 52.031 | 52.199 | 52.387 | 52.058 | 52.225 | 52.045 | 1.003 | 1.007 | 1.001 | 1.004 | 1.000 |
| fso35 grouped gate_up M=1 | 12.305 | 12.301 | 12.304 | 12.301 | 12.304 | 12.301 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| fso35 grouped gate_up M=2 | 22.527 | 22.540 | 22.535 | 22.530 | 22.505 | 22.527 | 1.001 | 1.000 | 1.000 | 0.999 | 1.000 |
| fso35 grouped gate_up M=4 | 40.026 | 40.100 | 40.017 | 40.064 | 40.040 | 40.040 | 1.002 | 1.000 | 1.001 | 1.000 | 1.000 |
| fso35 grouped down M=1 | 7.500 | 7.493 | 7.496 | 7.493 | 7.489 | 7.498 | 0.999 | 0.999 | 0.999 | 0.998 | 1.000 |
| fso35 grouped down M=2 | 12.375 | 12.378 | 12.368 | 12.371 | 12.360 | 12.366 | 1.000 | 0.999 | 1.000 | 0.999 | 0.999 |
| fso35 grouped down M=4 | 21.147 | 21.145 | 21.176 | 21.154 | 21.146 | 21.142 | 1.000 | 1.001 | 1.000 | 1.000 | 1.000 |
| fso35 layer layer M=1 | 23.518 | 22.944 | 23.022 | 23.409 | 22.919 | 23.520 | 0.976 | 0.979 | 0.995 | 0.975 | 1.000 |
| fso35 layer layer M=2 | 38.444 | 38.040 | 38.056 | 38.445 | 38.037 | 38.458 | 0.990 | 0.990 | 1.000 | 0.989 | 1.000 |
| fso35 layer layer M=4 | 64.205 | 63.824 | 63.974 | 64.166 | 63.952 | 64.211 | 0.994 | 0.996 | 0.999 | 0.996 | 1.000 |
| padded35 layer layer M=8 bucket=8,live=1 | 23.314 | 23.277 | 23.304 | 23.341 | 23.285 | 23.319 | 0.998 | 1.000 | 1.001 | 0.999 | 1.000 |
| padded35 layer layer M=32 bucket=32,live=1 | 23.625 | 23.464 | 23.553 | 23.556 | 23.450 | 23.602 | 0.993 | 0.997 | 0.997 | 0.993 | 0.999 |
| padded35 layer layer M=64 bucket=64,live=1 | 23.696 | 23.603 | 23.710 | 23.578 | 23.585 | 23.696 | 0.996 | 1.001 | 0.995 | 0.995 | 1.000 |
| padded35 layer layer M=64 bucket=64,live=16 | 191.496 | 191.628 | 191.658 | 191.459 | 191.574 | 191.509 | 1.001 | 1.001 | 1.000 | 1.000 | 1.000 |
| padded35 layer layer M=128 bucket=128,live=1 | 23.828 | 23.588 | 23.693 | 23.641 | 23.588 | 23.825 | 0.990 | 0.994 | 0.992 | 0.990 | 1.000 |
| padded35 layer layer M=256 bucket=256,live=1 | 26.005 | 25.606 | 25.709 | 25.874 | 25.597 | 25.983 | 0.985 | 0.989 | 0.995 | 0.984 | 0.999 |
| padded35 layer layer M=256 bucket=256,live=8 | 118.569 | 117.947 | 117.920 | 118.470 | 117.923 | 118.591 | 0.995 | 0.995 | 0.999 | 0.995 | 1.000 |
| padded35 layer layer M=256 bucket=256,live=64 | 419.751 | 419.514 | 419.593 | 419.823 | 419.504 | 419.871 | 0.999 | 1.000 | 1.000 | 0.999 | 1.000 |
| padded35 layer layer M=512 bucket=512,live=1 | 26.377 | 25.948 | 26.043 | 26.287 | 25.939 | 26.385 | 0.984 | 0.987 | 0.997 | 0.983 | 1.000 |
| padded35 layer layer M=512 bucket=512,live=128 | 478.820 | 479.391 | 479.442 | 478.740 | 479.398 | 478.809 | 1.001 | 1.001 | 1.000 | 1.001 | 1.000 |
| shared35 layer_shared layer M=1 | 30.484 | 29.488 | 29.562 | 29.908 | 29.465 | 29.999 | 0.967 | 0.970 | 0.981 | 0.967 | 0.984 |
| shared35 layer_shared layer M=2 | 45.300 | 44.477 | 44.573 | 44.813 | 44.465 | 44.820 | 0.982 | 0.984 | 0.989 | 0.982 | 0.989 |
round-to-round spread: 216 (arm, row) groups, max 0.42 % (RV ('fso35', 'grouped', 'down', 2, '')), > 1 %: 0

#### 7e55023 / e763f94 时的 MoE 表见 §6 末尾

#### mlp_fwd（Qwen3-4B MLP 块，完整 M 网格，o3m：A0 / B0 / RV）
| 行 | 030 | A0 (bb8a72c) | B0 (main) | RV (revert) | B0/A0 | RV/A0 | RV/B0 | RV/030 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| qwen3_4b_mlp_fwd mlp  M=1 | — | 52.348 | 52.789 | 52.284 | 1.008 | 0.999 | 0.990 | — | — |
| qwen3_4b_mlp_fwd mlp  M=1 | — | 55.366 | 54.511 | 53.207 | 0.985 | 0.961 | 0.976 | — | — |
| qwen3_4b_mlp_fwd mlp  M=2 | — | 52.603 | 52.905 | 52.504 | 1.006 | 0.998 | 0.992 | — | — |
| qwen3_4b_mlp_fwd mlp  M=2 | — | 55.321 | 54.613 | 53.203 | 0.987 | 0.962 | 0.974 | — | — |
| qwen3_4b_mlp_fwd mlp  M=4 | — | 52.602 | 52.996 | 52.571 | 1.007 | 0.999 | 0.992 | — | — |
| qwen3_4b_mlp_fwd mlp  M=4 | — | 55.375 | 54.667 | 53.310 | 0.987 | 0.963 | 0.975 | — | — |
| qwen3_4b_mlp_fwd mlp  M=8 | — | 52.610 | 52.990 | 52.559 | 1.007 | 0.999 | 0.992 | — | — |
| qwen3_4b_mlp_fwd mlp  M=8 | — | 55.527 | 54.682 | 53.288 | 0.985 | 0.960 | 0.975 | — | — |
| qwen3_4b_mlp_fwd mlp  M=16 | — | 52.634 | 53.143 | 52.602 | 1.010 | 0.999 | 0.990 | — | — |
| qwen3_4b_mlp_fwd mlp  M=16 | — | 55.882 | 54.716 | 53.313 | 0.979 | 0.954 | 0.974 | — | — |
| qwen3_4b_mlp_fwd mlp  M=32 | — | 53.531 | 53.869 | 53.288 | 1.006 | 0.995 | 0.989 | — | — |
| qwen3_4b_mlp_fwd mlp  M=32 | — | 56.314 | 53.923 | 53.903 | 0.958 | 0.957 | 1.000 | — | — |
| qwen3_4b_mlp_fwd mlp  M=64 | — | 54.152 | 54.691 | 54.145 | 1.010 | 1.000 | 0.990 | — | — |
| qwen3_4b_mlp_fwd mlp  M=64 | — | 57.153 | 54.855 | 54.894 | 0.960 | 0.960 | 1.001 | — | — |
| qwen3_4b_mlp_fwd mlp  M=96 | — | 56.392 | 56.742 | 56.545 | 1.006 | 1.003 | 0.997 | — | — |
| qwen3_4b_mlp_fwd mlp  M=96 | — | 57.324 | 56.749 | 56.761 | 0.990 | 0.990 | 1.000 | — | — |
| qwen3_4b_mlp_fwd mlp  M=128 | — | 56.764 | 58.150 | 57.908 | 1.024 | 1.020 | 0.996 | — | — |
| qwen3_4b_mlp_fwd mlp  M=128 | — | 57.888 | 57.889 | 57.945 | 1.000 | 1.001 | 1.001 | — | — |
| qwen3_4b_mlp_fwd mlp  M=160 | — | 59.778 | 62.205 | 61.868 | 1.041 | 1.035 | 0.995 | — | **未恢复** |
| qwen3_4b_mlp_fwd mlp  M=160 | — | 62.927 | 61.558 | 61.568 | 0.978 | 0.978 | 1.000 | — | — |
| qwen3_4b_mlp_fwd mlp  M=192 | — | 63.370 | 66.434 | 66.308 | 1.048 | 1.046 | 0.998 | — | **未恢复** |
| qwen3_4b_mlp_fwd mlp  M=192 | — | 72.916 | 66.932 | 66.791 | 0.918 | 0.916 | 0.998 | — | — |
| qwen3_4b_mlp_fwd mlp  M=256 | — | 70.687 | 75.276 | 75.162 | 1.065 | 1.063 | 0.998 | — | **未恢复** |
| qwen3_4b_mlp_fwd mlp  M=256 | — | 75.921 | 76.002 | 75.996 | 1.001 | 1.001 | 1.000 | — | — |
| qwen3_4b_mlp_fwd mlp  M=512 | — | 129.745 | 129.778 | 129.808 | 1.000 | 1.000 | 1.000 | — | — |
| qwen3_4b_mlp_fwd mlp  M=512 | — | 136.356 | 136.418 | 135.641 | 1.000 | 0.995 | 0.994 | — | — |
| qwen3_4b_mlp_fwd mlp  M=1024 | — | 248.905 | 248.958 | 243.600 | 1.000 | 0.979 | 0.978 | — | — |
| qwen3_4b_mlp_fwd mlp  M=1024 | — | 252.363 | 252.788 | 252.529 | 1.002 | 1.001 | 0.999 | — | — |
| qwen3_4b_mlp_fwd mlp  M=2048 | — | 512.165 | 512.242 | 514.414 | 1.000 | 1.004 | 1.004 | — | — |
| qwen3_4b_mlp_fwd mlp  M=2048 | — | 530.859 | 534.204 | 534.925 | 1.006 | 1.008 | 1.001 | — | — |
| qwen3_4b_mlp_fwd mlp  M=4096 | — | 1033.236 | 1034.374 | 1034.297 | 1.001 | 1.001 | 1.000 | — | — |
| qwen3_4b_mlp_fwd mlp  M=4096 | — | 1116.892 | 1107.318 | 1106.697 | 0.991 | 0.991 | 0.999 | — | — |
| qwen3_4b_mlp_fwd mlp  M=8192 | — | 2070.293 | 2078.889 | 2074.838 | 1.004 | 1.002 | 0.998 | — | — |
| qwen3_4b_mlp_fwd mlp  M=8192 | — | 2303.000 | 2262.569 | 2260.641 | 0.982 | 0.982 | 0.999 | — | — |

#### bench_abba_cliffs `sm120_llm_tp2`（`fso.dense.linear` 的 bf16 输入路径，o_tp2 / qkv_tp2；ab3：A = 0.3.0，B = RV，3 轮 A-B-B-A，判定是 harness 自己的）
| point | 0.3.0 µs [CI95]（ab3 A） | RV µs [CI95]（ab3 B） | RV/0.3.0 | harness verdict | bb8a72c µs（ab1 A） | bdc58b3 µs（ab1 B） | RV/bb8a72c（跨 run） |
|---|---|---|---|---|---|---|---|
| llm_o_tp2_fso_today_M1 | 2.970 [2.965, 2.975] | 2.948 [2.941, 2.958] | 0.993 | PASS (v2_le_030) | 2.925 | 4.109 | 1.008 |
| llm_o_tp2_fso_epi_M1 | 2.971 [2.965, 2.974] | 2.943 [2.932, 2.954] | 0.991 | PASS (v2_le_030) | 2.932 | 4.104 | 1.003 |
| llm_o_tp2_fso_today_M2 | 3.035 [3.033, 3.041] | 2.969 [2.965, 2.973] | 0.978 | PASS (v2_le_030) | 2.953 | 4.225 | 1.006 |
| llm_o_tp2_fso_epi_M2 | 3.037 [3.033, 3.040] | 2.973 [2.968, 2.985] | 0.979 | PASS (v2_le_030) | 2.957 | 4.216 | 1.006 |
| llm_o_tp2_fso_today_M4 | 3.199 [3.194, 3.204] | 3.033 [3.023, 3.054] | 0.948 | PASS (v2_le_030) | 3.020 | 4.342 | 1.004 |
| llm_o_tp2_fso_epi_M4 | 3.202 [3.194, 3.205] | 3.034 [3.029, 3.039] | 0.948 | PASS (v2_le_030) | 3.022 | 4.341 | 1.004 |
| llm_qkv_tp2_fso_today_M1 | 3.889 [3.885, 3.895] | 3.602 [3.586, 3.610] | 0.926 | PASS (v2_le_030) | 3.587 | 4.797 | 1.004 |
| llm_qkv_tp2_fso_today_M2 | 4.005 [4.001, 4.009] | 3.686 [3.670, 3.693] | 0.920 | PASS (v2_le_030) | 3.671 | 4.949 | 1.004 |

（来源：`T5_measure/abba/pod/ab3_030_vs_RV/abba_sm120.json`、`ab1_bb8a72c_vs_bdc58b3/abba_sm120.json`，harness 原样）

## 5. 没有恢复的（以及为什么）

1. **MoE grouped GEMM 的 wait 前序言**（bb8a72c 时 host 传 `pdl = 2`）。**后来用户批准了 D2'，在 fso 自己的 MoE layer 里已经恢复，见 §6；独立的 raw grouped 入口仍然不恢复。** 下面是批准之前的记录。
   - 这条路径在 wait 之前读 `masked_m` / `blk0`，即 MoE routing kernel 写的每个专家的 token 数和块偏移，不是权重。
   - 按当时"wait 前只允许读权重"的规则不能恢复。host 仍只传 0 / 1，kernel 里的 `pdl == 2` 分支不改。
   - 结果：独立 grouped GEMM（官方 MoE 表的 `fso_mxfp8_grouped` 行）停在 bdc58b3 的水平；MoE layer 只回收了 glue / 量化提前触发的那部分（§4.3 的 MoE 表）。
   - 要恢复，得用户允许"两跳以前的 routing 元数据"这一类读。S4 §4 例外 (b)：`masked_m` 由 routing 写；FC1 的直接前驱是量化 gather，它先 wait 再触发，所以 FC1 开始时 routing 一定已经完成。允许的话，只在 fso 自己的 MoE layer 里传 2，MoE 小 M 能回到 bb8a72c。
   - 下表来自 T5 的 MoE probe（官方 MoE bench 原样，同卡正序 + 倒序）。pFM 是"smallm + 全部 DP / reduce + 量化 / glue 触发、不传 2"。它含 gather 的触发，所以在 MoE layer 小 M 上比本分支（RV2）略快，≤ 2.5%，见 §4.3 的变体表；pFM2 是在 pFM 上再传 2：

| 行（T5 MoE probe，官方 MoE bench 原样） | 030 | A0 | B0 | pFM（不传 2） | pFM2（再加 grouped `pdl=2`） | pFM/030 | pFM2/030 |
|---|---|---|---|---|---|---|---|
| ep2_35 layer layer M=1 | 13.888 | 13.170 | 15.020 | 14.603 | 13.426 | 1.051 | 0.967 |
| ep2_35 layer layer M=2 | 23.897 | 22.758 | 24.258 | 24.038 | 23.081 | 1.006 | 0.966 |
| ep2_35 layer layer M=4 | 34.898 | 32.770 | 35.414 | 35.161 | 33.064 | 1.008 | 0.947 |
| fso30 grouped gate_up M=1 | 17.224 | 16.188 | 17.179 | 17.180 | 16.189 | 0.997 | 0.940 |
| fso30 grouped gate_up M=2 | 33.813 | 31.899 | 32.377 | 32.366 | 31.853 | 0.957 | 0.942 |
| fso30 grouped down M=1 | 9.351 | 7.687 | 9.505 | 9.494 | 7.689 | 1.015 | 0.822 |
| fso30 grouped down M=2 | 16.547 | 15.623 | 16.927 | 16.923 | 15.634 | 1.023 | 0.945 |
| fso30 layer layer M=1 | 29.828 | 28.344 | 30.188 | 29.840 | 28.366 | 1.000 | 0.951 |
| fso30 layer layer M=2 | 53.599 | 50.686 | 52.065 | 52.293 | 51.234 | 0.976 | 0.956 |
| fso35 grouped gate_up M=1 | 11.959 | 11.465 | 12.298 | 12.313 | 11.479 | 1.030 | 0.960 |
| fso35 grouped gate_up M=2 | 22.184 | 20.870 | 22.509 | 22.529 | 20.876 | 1.016 | 0.941 |
| fso35 grouped gate_up M=4 | 40.589 | 38.650 | 40.031 | 40.071 | 38.579 | 0.987 | 0.950 |
| fso35 grouped down M=1 | 5.970 | 5.791 | 7.493 | 7.495 | 5.799 | 1.255 | 0.971 |
| fso35 grouped down M=2 | 11.533 | 10.308 | 12.365 | 12.365 | 10.291 | 1.072 | 0.892 |
| fso35 grouped down M=4 | 20.652 | 19.172 | 21.154 | 21.145 | 19.145 | 1.024 | 0.927 |
| fso35 layer layer M=1 | 21.760 | 21.539 | 23.523 | 22.941 | 21.873 | 1.054 | 1.005 |
| fso35 layer layer M=2 | 37.650 | 36.016 | 38.441 | 38.063 | 36.432 | 1.011 | 0.968 |
| fso35 layer layer M=4 | 64.498 | 61.472 | 64.232 | 63.778 | 61.626 | 0.989 | 0.955 |
| padded35 layer layer M=8 bucket=8 | 22.311 | 21.265 | 23.313 | 23.258 | 21.591 | 1.042 | 0.968 |
| padded35 layer layer M=32 bucket=32 | 22.960 | 21.468 | 23.625 | 23.444 | 21.971 | 1.021 | 0.957 |
| padded35 layer layer M=64 bucket=64 | 23.428 | 21.559 | 23.672 | 23.593 | 22.493 | 1.007 | 0.960 |
| padded35 layer layer M=128 bucket=128 | 24.919 | 22.485 | 23.830 | 23.600 | 22.666 | 0.947 | 0.910 |
| padded35 layer layer M=256 bucket=256 | 24.765 | 22.821 | 25.990 | 25.606 | 24.050 | 1.034 | 0.971 |
| padded35 layer layer M=512 bucket=512 | 25.466 | 23.918 | 26.375 | 25.942 | 24.023 | 1.019 | 0.943 |
| shared35 layer_shared layer M=1 | 31.471 | 28.356 | 30.483 | 29.481 | 28.438 | 0.937 | 0.904 |
| shared35 layer_shared layer M=2 | 47.250 | 42.542 | 45.294 | 44.476 | 42.646 | 0.941 | 0.903 |

2. **`quantize_1x32_grouped_gather` 的提前触发**：见 §4.3 的变体表（e763f94）。
3. **64x128 DP 和 split-K reduce 的提前触发**。bb8a72c 有这两处，本分支不恢复：o1 的官方表上，恢复了它们的原型（pS / pFM2）在若干 M = 32–256 的格子上比 main 慢 1–4%，违反"不许比 main 慢"（`~/fso-work/opt/specs/T5_measure/official/REGRESS_VS_B0.md`、`PER_KERNEL_EFFECT.md`）。
4. **split-K 的 fp32 部分和**。这是 b0db612 有意的数值改动（单次舍入）。用户要求保留 b0db612 的其余改动，所以保留。代价：wo / gdn_out_proj / down 在 M = 128 / 256 仍比 bb8a72c 慢，但都比 0.3.0 快（§4.3 未达标表的 RV/030 列）。
5. **Stream-K 大 M**（M = 1024）：不在 M ≤ 256 的范围，机制未定位（T5 规格 §8）。
6. **bb8a72c 时就落后 0.3.0 的格子**，不是这次回退引入的：shared_down M=16、wo / gdn_out_proj M=64、4b wo M=32、gdn_in_proj M=192（T5 规格 §8）。

## 6. D2'：fso 自己的 MoE layer 里，grouped GEMM 在 wait 前读 routing 输出（用户 2026-12-11 批准；`1ffa72f`，测试修正 `956b6da`，gather 触发 `b51d746`）

**改了什么**
- `python/fish_scales_ops/_ops/moe/prewait.py`（新文件）：作用域标记 `routing_prewait_ok()`。
- `_ops/moe/sm120.py` 的 `_resolve_moe_grouped_route`：作用域打开、且 PDL 开时，grouped launch 传 `pdl = 2`，否则仍是 1 / 0。kernel 一行没改：`pdl == 2` 分支在 bb8a72c 时就存在（S4 / v1.2 的 46 个 gate_pdl2 FAIL 就是它），这里只是在特定调用里再次打开。
- `gemm/mxfp8.py` 的两条 layer 链（compact 布局 `_moe_layer_mxfp8_compact`、masked-slab 布局 `_moe_layer_mxfp8`）只在每个 grouped GEMM 调用外面包这个作用域。routing、gather、SiLU 量化、combine、torch fill、`join()` 都不在作用域里。
- `kernels/sm120/quant.py`（b51d746）：gather 重新在 wait 之后立刻触发。这样 FC1（pdl = 2）能在 gather 收尾时就开始做 routing 前缀扫描和权重预取，即原型 pFM2 的顺序。
  - 只有 1ffa72f 时，layer 格子只回来大约一半（o5m，下面的 RV5 表）；pFM2 在同样的格子上离 bb8a72c ≤ 2%（o1）。
  - e763f94 当时去掉这个触发，是因为没有 pdl = 2 时它让 30a3 ep2 layer M=1 比 main 慢 3%。
- 覆盖的入口：`fso.moe.layer`（`fish_scales_ops::moe_layer`）、`compat.moe_layer_mxfp8_sm120`、`moe_block_mxfp8_sm120`，它们都走这两个函数。
- 不覆盖的入口：用户自己直接调用的 `linear_mxfp8_grouped_*`（raw 入口），仍是 pdl 1（测试 `test_sm120_raw_grouped_entry_keeps_pdl1`）。官方 MoE 表的 `fso_mxfp8_grouped` 行就是这种 raw 调用，所以那几格不会恢复，这是按范围有意为之。
- 不变量写在 `prewait.py` 的模块说明、`_resolve_moe_grouped_route`、两条 layer 链的注释，以及中间 kernel 的触发 / 序言处：gather 和 SiLU 量化的序言、grouped kernel 的 6 处 `pdl_launch_dependents_fence()`。

**为什么安全：writer 和 reader 之间隔着谁（从代码和实际 launch 顺序两方面确认）**
- 两种布局的链都是：`moe_build_routing(_compact)`（写 `masked_m` / `blk0`）→ `quantize_1x32_grouped_gather(_out)`（只写 hq / sh）→ grouped FC1 → [`silu_chunk_mul_quantize_1x32_grouped(_out)`] → [scatter 变体：`dst.zero_()` / `copy_` / `mul` 这类 torch kernel，不带 PDL 属性] → grouped FC2 → `moe_combine`。
  - S4 规格写"grouped kernel 的直接前驱写 masked_m"，与代码不符：sm120 的 grouped op 方法（`_ops/moe/sm120.py`）只启动 grouped kernel 本身，不带辅助 kernel；routing 和 grouped 之间一定隔着 gather。
  - ep2（非本地专家的 id 为 -1）、padded（只有少数行 live，其余 id 为 -1）、shared（layer 之后再跑共享专家的 dense 链）走的是同一条链，只是 routing 的输入不同。
  - fused-combine scatter（`FSO_MOE_FUSED_COMBINE=1`）的 FC2 前面是 torch fill。
  - sm_100 的 fc1_fc2 融合路径（`fused_slot` 只在 sm_100 上开）也包了作用域，但 sm_100 backend 不读这个标记。
- routing kernel 从来不是 grouped GEMM 的直接前驱。紧跟在 routing 后面的是 gather（或者不带 PDL 的 torch kernel，那就是完整的 stream 顺序）。
  - gather 只在自己的 wait 之后触发（b51d746 起；之前是根本不触发），而且在任何线程路径上都要先 wait 才能结束。
  - 所以 gather 放行任何后继之前，routing 一定已经完成；之后链上的每一次 launch 都在 routing 完成之后。
  - 中间其他 kernel（SiLU 量化、作为 FC2 前驱的 FC1）的显式触发也都在自己的 wait 之后。
- 机械检查（`runs/perf/t5_revert/prewait/d2_sass_check.py`，hand_prewait 风格，P13 各类保守处理，另外认出 ELECT 选一个 lane 的写法和进位谓词输出）：
  - A：中间 kernel 在 host 可能传的 pdl 值下，没有 wait 之前就能到达的 PREEXIT。gather / SiLU 在任何线程路径上都没有 wait 之前就能到达的 EXIT；grouped kernel 的线程 0 也没有。
    - grouped kernel 里唯一不 wait 就退出的路径，是 TMA warp 的 1–31 号 lane。它们的退出不会放行 CTA：CTA 的放行要么是 wait 之后的显式触发，要么是整个 CTA 结束，而线程 0 结束之前一定 wait 过。
  - B：grouped GEMM 在 pdl = 2 时 wait 之前读的东西只有四样：`masked_m`、`blk0`、`SW_u32`（专家权重 scale）、`tma_b` 描述符（专家权重；从描述符地址 = 参数基址 + 0xc0 认出来）。地址也只来自整数参数和线程 / 块号，没有写，也没有 PREEXIT。A / SA / D / out / row_map / weight_of_slot 都在 wait 之后。

A（中间 kernel 的放行位置）：88/88 行 PASS；B（grouped GEMM 在 pdl = 2 时 wait 前读什么）：42/42 行 PASS。全表在 `runs/perf/t5_revert/prewait/D2_SASS_CHECK_rv6.md`（`d2_sass_check.py` 生成，分支头的构建）。

<details><summary>展开 A、B 两张表</summary>

**A.** Intermediate kernels: trigger / release position

| cubin | function | pdl | A1 PREEXIT before wait | A2/A3 EXIT before wait | other-thread exits before wait | verdict |
|---|---|---|---|---|---|---|
| moe_grouped_bf16_dec16x128 | `kernel_cutlass_moe_grouped_bf16_dec16x128_kernel…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_dec16x128 | `kernel_cutlass_moe_grouped_bf16_dec16x128_kernel…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_dec16x128 | `kernel_cutlass_moe_grouped_bf16_dec16x128_kernel…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_dec16x128 | `kernel_cutlass_moe_grouped_bf16_dec16x128_kernel…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_dec16x128s4 | `kernel_cutlass_moe_grouped_bf16_dec16x128s4_kern…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_dec16x128s4 | `kernel_cutlass_moe_grouped_bf16_dec16x128s4_kern…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_dec16x128s4 | `kernel_cutlass_moe_grouped_bf16_dec16x128s4_kern…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_dec16x128s4 | `kernel_cutlass_moe_grouped_bf16_dec16x128s4_kern…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_decode | `kernel_cutlass_moe_grouped_bf16_decode_kernel_Co…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_decode | `kernel_cutlass_moe_grouped_bf16_decode_kernel_Co…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_decode | `kernel_cutlass_moe_grouped_bf16_decode_kernel_Co…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_decode | `kernel_cutlass_moe_grouped_bf16_decode_kernel_Co…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_mid32 | `kernel_cutlass_moe_grouped_bf16_mid32_kernel_Cop…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_mid32 | `kernel_cutlass_moe_grouped_bf16_mid32_kernel_Cop…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_mid32 | `kernel_cutlass_moe_grouped_bf16_mid32_kernel_Cop…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_mid32 | `kernel_cutlass_moe_grouped_bf16_mid32_kernel_Cop…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_mid32x64s3 | `kernel_cutlass_moe_grouped_bf16_mid32x64s3_kerne…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_mid32x64s3 | `kernel_cutlass_moe_grouped_bf16_mid32x64s3_kerne…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_mid32x64s3 | `kernel_cutlass_moe_grouped_bf16_mid32x64s3_kerne…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_mid32x64s3 | `kernel_cutlass_moe_grouped_bf16_mid32x64s3_kerne…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_pf64 | `kernel_cutlass_moe_grouped_bf16_pf64_kernel_Copy…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_pf64 | `kernel_cutlass_moe_grouped_bf16_pf64_kernel_Copy…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_pf64 | `kernel_cutlass_moe_grouped_bf16_pf64_kernel_Copy…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_pf64 | `kernel_cutlass_moe_grouped_bf16_pf64_kernel_Copy…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_pf64x256 | `kernel_cutlass_moe_grouped_bf16_pf64x256_kernel_…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_pf64x256 | `kernel_cutlass_moe_grouped_bf16_pf64x256_kernel_…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_bf16_pf64x256 | `kernel_cutlass_moe_grouped_bf16_pf64x256_kernel_…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_bf16_pf64x256 | `kernel_cutlass_moe_grouped_bf16_pf64x256_kernel_…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_combine_decode | `kernel_cutlass_moe_grouped_combine_decode_kernel…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_combine_decode | `kernel_cutlass_moe_grouped_combine_decode_kernel…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_combine_decode | `kernel_cutlass_moe_grouped_combine_decode_kernel…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_combine_decode | `kernel_cutlass_moe_grouped_combine_decode_kernel…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_combine_mid32 | `kernel_cutlass_moe_grouped_combine_mid32_kernel_…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_combine_mid32 | `kernel_cutlass_moe_grouped_combine_mid32_kernel_…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_combine_mid32 | `kernel_cutlass_moe_grouped_combine_mid32_kernel_…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_combine_mid32 | `kernel_cutlass_moe_grouped_combine_mid32_kernel_…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_combine_pf64 | `kernel_cutlass_moe_grouped_combine_pf64_kernel_C…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_combine_pf64 | `kernel_cutlass_moe_grouped_combine_pf64_kernel_C…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_combine_pf64 | `kernel_cutlass_moe_grouped_combine_pf64_kernel_C…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_combine_pf64 | `kernel_cutlass_moe_grouped_combine_pf64_kernel_C…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_compact_bf16 | `kernel_cutlass_moe_grouped_compact_bf16_kernel_C…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_compact_bf16 | `kernel_cutlass_moe_grouped_compact_bf16_kernel_C…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_compact_bf16 | `kernel_cutlass_moe_grouped_compact_bf16_kernel_C…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_compact_bf16 | `kernel_cutlass_moe_grouped_compact_bf16_kernel_C…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_compact_combine | `kernel_cutlass_moe_grouped_compact_combine_kerne…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_compact_combine | `kernel_cutlass_moe_grouped_compact_combine_kerne…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_compact_combine | `kernel_cutlass_moe_grouped_compact_combine_kerne…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_compact_combine | `kernel_cutlass_moe_grouped_compact_combine_kerne…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_compact_swiglu | `kernel_cutlass_moe_grouped_compact_swiglu_kernel…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_compact_swiglu | `kernel_cutlass_moe_grouped_compact_swiglu_kernel…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_compact_swiglu | `kernel_cutlass_moe_grouped_compact_swiglu_kernel…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_compact_swiglu | `kernel_cutlass_moe_grouped_compact_swiglu_kernel…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_masked_bf16 | `kernel_cutlass_moe_grouped_masked_bf16_kernel_Co…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_masked_bf16 | `kernel_cutlass_moe_grouped_masked_bf16_kernel_Co…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_masked_bf16 | `kernel_cutlass_moe_grouped_masked_bf16_kernel_Co…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_masked_bf16 | `kernel_cutlass_moe_grouped_masked_bf16_kernel_Co…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_masked_combine | `kernel_cutlass_moe_grouped_masked_combine_kernel…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_masked_combine | `kernel_cutlass_moe_grouped_masked_combine_kernel…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_masked_combine | `kernel_cutlass_moe_grouped_masked_combine_kernel…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_masked_combine | `kernel_cutlass_moe_grouped_masked_combine_kernel…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_masked_swiglu | `kernel_cutlass_moe_grouped_masked_swiglu_kernel_…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_masked_swiglu | `kernel_cutlass_moe_grouped_masked_swiglu_kernel_…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_masked_swiglu | `kernel_cutlass_moe_grouped_masked_swiglu_kernel_…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_masked_swiglu | `kernel_cutlass_moe_grouped_masked_swiglu_kernel_…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_swiglu_dec16x128 | `kernel_cutlass_moe_grouped_swiglu_dec16x128_kern…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_swiglu_dec16x128 | `kernel_cutlass_moe_grouped_swiglu_dec16x128_kern…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_swiglu_dec16x128 | `kernel_cutlass_moe_grouped_swiglu_dec16x128_kern…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_swiglu_dec16x128 | `kernel_cutlass_moe_grouped_swiglu_dec16x128_kern…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_swiglu_decode | `kernel_cutlass_moe_grouped_swiglu_decode_kernel_…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_swiglu_decode | `kernel_cutlass_moe_grouped_swiglu_decode_kernel_…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_swiglu_decode | `kernel_cutlass_moe_grouped_swiglu_decode_kernel_…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_swiglu_decode | `kernel_cutlass_moe_grouped_swiglu_decode_kernel_…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_swiglu_mid32 | `kernel_cutlass_moe_grouped_swiglu_mid32_kernel_C…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_swiglu_mid32 | `kernel_cutlass_moe_grouped_swiglu_mid32_kernel_C…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_swiglu_mid32 | `kernel_cutlass_moe_grouped_swiglu_mid32_kernel_C…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_swiglu_mid32 | `kernel_cutlass_moe_grouped_swiglu_mid32_kernel_C…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_swiglu_pf64 | `kernel_cutlass_moe_grouped_swiglu_pf64_kernel_Co…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_swiglu_pf64 | `kernel_cutlass_moe_grouped_swiglu_pf64_kernel_Co…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_swiglu_pf64 | `kernel_cutlass_moe_grouped_swiglu_pf64_kernel_Co…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_swiglu_pf64 | `kernel_cutlass_moe_grouped_swiglu_pf64_kernel_Co…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_swiglu_pf64x256 | `kernel_cutlass_moe_grouped_swiglu_pf64x256_kerne…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_swiglu_pf64x256 | `kernel_cutlass_moe_grouped_swiglu_pf64x256_kerne…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| moe_grouped_swiglu_pf64x256 | `kernel_cutlass_moe_grouped_swiglu_pf64x256_kerne…` | 1 | 0 | thread 0: 0 | 0 | PASS |
| moe_grouped_swiglu_pf64x256 | `kernel_cutlass_moe_grouped_swiglu_pf64x256_kerne…` | 2 | 0 | thread 0: 0 | 1 | PASS |
| quantize_1x32_grouped_gather | `kernel_cutlass__quantize_1x32_grouped_gather_ker…` | 1 | 0 | any thread: 0 | — | PASS |
| quantize_1x32_grouped_gather | `kernel_cutlass__quantize_1x32_grouped_gather_ker…` | 1 | 0 | any thread: 0 | — | PASS |
| silu_chunk_mul_quantize_1x32_grouped | `kernel_cutlass__silu_chunk_mul_quantize_1x32_gro…` | 1 | 0 | any thread: 0 | — | PASS |
| silu_chunk_mul_quantize_1x32_grouped | `kernel_cutlass__silu_chunk_mul_quantize_1x32_gro…` | 1 | 0 | any thread: 0 | — | PASS |


**B.** Grouped GEMMs, pdl = 2: what is read before the wait

| cubin | function | pre-wait reads (any thread) | by parameter | other leaves | writes / PREEXIT before wait | verdict |
|---|---|---|---|---|---|---|
| moe_grouped_bf16_dec16x128 | `kernel_cutlass_moe_grouped_bf16_dec16x128_kernel…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 26, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_dec16x128 | `kernel_cutlass_moe_grouped_bf16_dec16x128_kernel…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 26, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_dec16x128s4 | `kernel_cutlass_moe_grouped_bf16_dec16x128s4_kern…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 30, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_dec16x128s4 | `kernel_cutlass_moe_grouped_bf16_dec16x128s4_kern…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 30, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_decode | `kernel_cutlass_moe_grouped_bf16_decode_kernel_Co…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 30, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_decode | `kernel_cutlass_moe_grouped_bf16_decode_kernel_Co…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 30, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_mid32 | `kernel_cutlass_moe_grouped_bf16_mid32_kernel_Cop…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 26, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_mid32 | `kernel_cutlass_moe_grouped_bf16_mid32_kernel_Cop…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 26, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_mid32x64s3 | `kernel_cutlass_moe_grouped_bf16_mid32x64s3_kerne…` | 32 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 3, 'blk0': 2, 'masked_m': 26, 'tma_b': 3} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_mid32x64s3 | `kernel_cutlass_moe_grouped_bf16_mid32x64s3_kerne…` | 32 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 3, 'blk0': 2, 'masked_m': 26, 'tma_b': 3} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_pf64 | `kernel_cutlass_moe_grouped_bf16_pf64_kernel_Copy…` | 32 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 3, 'blk0': 2, 'masked_m': 26, 'tma_b': 3} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_pf64 | `kernel_cutlass_moe_grouped_bf16_pf64_kernel_Copy…` | 32 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 3, 'blk0': 2, 'masked_m': 26, 'tma_b': 3} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_pf64x256 | `kernel_cutlass_moe_grouped_bf16_pf64x256_kernel_…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 26, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_bf16_pf64x256 | `kernel_cutlass_moe_grouped_bf16_pf64x256_kernel_…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 26, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_combine_decode | `kernel_cutlass_moe_grouped_combine_decode_kernel…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 30, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_combine_decode | `kernel_cutlass_moe_grouped_combine_decode_kernel…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 30, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_combine_mid32 | `kernel_cutlass_moe_grouped_combine_mid32_kernel_…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 26, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_combine_mid32 | `kernel_cutlass_moe_grouped_combine_mid32_kernel_…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 26, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_combine_pf64 | `kernel_cutlass_moe_grouped_combine_pf64_kernel_C…` | 32 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 3, 'blk0': 2, 'masked_m': 29, 'tma_b': 3} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_combine_pf64 | `kernel_cutlass_moe_grouped_combine_pf64_kernel_C…` | 32 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 3, 'blk0': 2, 'masked_m': 29, 'tma_b': 3} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_compact_bf16 | `kernel_cutlass_moe_grouped_compact_bf16_kernel_C…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 25, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_compact_bf16 | `kernel_cutlass_moe_grouped_compact_bf16_kernel_C…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 25, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_compact_combine | `kernel_cutlass_moe_grouped_compact_combine_kerne…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 28, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_compact_combine | `kernel_cutlass_moe_grouped_compact_combine_kerne…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 28, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_compact_swiglu | `kernel_cutlass_moe_grouped_compact_swiglu_kernel…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 25, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_compact_swiglu | `kernel_cutlass_moe_grouped_compact_swiglu_kernel…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 25, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_masked_bf16 | `kernel_cutlass_moe_grouped_masked_bf16_kernel_Co…` | 28 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'masked_m': 24, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_masked_bf16 | `kernel_cutlass_moe_grouped_masked_bf16_kernel_Co…` | 28 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'masked_m': 24, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_masked_combine | `kernel_cutlass_moe_grouped_masked_combine_kernel…` | 28 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'masked_m': 26, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_masked_combine | `kernel_cutlass_moe_grouped_masked_combine_kernel…` | 28 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'masked_m': 26, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_masked_swiglu | `kernel_cutlass_moe_grouped_masked_swiglu_kernel_…` | 28 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'masked_m': 24, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_masked_swiglu | `kernel_cutlass_moe_grouped_masked_swiglu_kernel_…` | 28 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'masked_m': 24, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_swiglu_dec16x128 | `kernel_cutlass_moe_grouped_swiglu_dec16x128_kern…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 30, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_swiglu_dec16x128 | `kernel_cutlass_moe_grouped_swiglu_dec16x128_kern…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 30, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_swiglu_decode | `kernel_cutlass_moe_grouped_swiglu_decode_kernel_…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 30, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_swiglu_decode | `kernel_cutlass_moe_grouped_swiglu_decode_kernel_…` | 34 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 4, 'blk0': 2, 'masked_m': 30, 'tma_b': 4} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_swiglu_mid32 | `kernel_cutlass_moe_grouped_swiglu_mid32_kernel_C…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 25, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_swiglu_mid32 | `kernel_cutlass_moe_grouped_swiglu_mid32_kernel_C…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 25, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_swiglu_pf64 | `kernel_cutlass_moe_grouped_swiglu_pf64_kernel_Co…` | 32 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 3, 'blk0': 2, 'masked_m': 25, 'tma_b': 3} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_swiglu_pf64 | `kernel_cutlass_moe_grouped_swiglu_pf64_kernel_Co…` | 32 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 3, 'blk0': 2, 'masked_m': 25, 'tma_b': 3} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_swiglu_pf64x256 | `kernel_cutlass_moe_grouped_swiglu_pf64x256_kerne…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 28, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |
| moe_grouped_swiglu_pf64x256 | `kernel_cutlass_moe_grouped_swiglu_pf64x256_kerne…` | 30 (0 not allowed; shared stores 154, all allowed: True) | {'SW_u32': 2, 'blk0': 2, 'masked_m': 28, 'tma_b': 2} | DRV:0x358, SR | 0 | PASS |

</details>

- launch 顺序测试 `tests/moe/test_sm120_moe_prewait_chain.py` 覆盖 12 种 layer 情形（compact / masked × uniform / ep / padded，含共享专家和 fused combine），用 torch.profiler 记录 GPU 上的 kernel 顺序，逐个 grouped GEMM 检查：
  - routing 不是它的直接前驱；
  - routing 后面紧跟的是 gather 或 torch kernel；
  - 两者之间只出现 SASS 检查覆盖过的 kernel；
  - 层内每个 grouped launch 收到 pdl 2（PDL 关时 0）；
  - 输出与关掉作用域（pdl 1）时逐位相同，eager 和 graph 重放都比。
- 另有一个用例检查 raw grouped 入口仍是 pdl 1。

| 运行（卡 3，各自一次 gpulock） | 被测代码 | tests | failures | errors | skipped |
|---|---|---|---|---|---|
| 新测试 test_sm120_moe_prewait_chain.py，PDL 开 | RV6（分支头） | 13 | 0 | 0 | 0 |
| 同上，`FSO_DISABLE_PDL=1` | RV6 | 13 | 0 | 0 | 0 |
| test_sm120_weight_copy_pdl.py，PDL 开 | RV6 | 3 | 0 | 0 | 0 |
| tests/{dense,moe,quant}/*_correctness.py，PDL 开 | RV6 | 22 | 0 | 0 | 4 |
| 同上，`FSO_DISABLE_PDL=1` | RV6 | 22 | 0 | 0 | 4 |
| 新测试，PDL 开 | RV5（1ffa72f + 956b6da 的测试） | 13 | 0 | 0 | 0 |
| 同上，`FSO_DISABLE_PDL=1` | RV5 | 13 | 0 | 0 | 0 |
| 负对照：同一测试跑在 a922d88 上（层内 grouped 仍是 pdl 1），应当失败 | a922d88 + 新测试 | 13 | 12 | 0 | 0 |
| tests/{dense,moe,quant}/*_correctness.py，PDL 开 | RV5 | 22 | 0 | 0 | 4 |
| 同上，`FSO_DISABLE_PDL=1` | RV5 | 22 | 0 | 0 | 4 |

S4 `race_check.py`（同一个 graph 里 [A, B, A, B]，临时缓冲复用，dense 链和 `fso.moe.layer` 链，M = 1 / 16 / 64 / 256，PDL 开 / 关）：16/16 行 ok（`rv6/race_check.jsonl`）。

S4 `race_check.py`（同一个 graph 里 [A, B, A, B]，临时缓冲复用，dense 链和 `fso.moe.layer` 链，M = 1 / 16 / 64 / 256，PDL 开 / 关）：16/16 行 ok（`rv5/race_check.jsonl`）。

**性能（官方 run_perf，锁定的卡 1）**
- o6m：MoE 五张表，030 A0 B0 RV6 正序 + 倒序，同一会话。§4.3 的计数表和 MoE 表的 MoE 行取自这里。
- o5m：同样的配置，跑的是 RV5（1ffa72f，还没有 gather 触发），表在本节末尾。
- 结果（计数见 §4.3）：
  - RV6：B0 比 bb8a72c 慢 > 3% 的 35 个 MoE 格子里 19 格回到 ≤ bb8a72c × 1.02，没有格子比 main 慢；
  - RV5（没有 gather 触发）：只有 7 格回到 ≤ bb8a72c × 1.02；
  - 没回来的是 raw grouped 的 11 格（按范围）和 5 个 layer 格子（离 bb8a72c 2–6%，比 main 快 4–11%）。

**dense 没有变**：D2' 只改 MoE 的 host 代码，.so 与 e763f94 逐字节相同。o5d 是 dense_A/B/C 上 RV4（a922d88）与 RV5 的同会话 A-B-B-A：

o5d（dense_A/B/C，M ≤ 256，RV4 RV5 RV5 RV4）：234 格，RV5/RV4 中位数 1.0001，最小 0.9976，最大 1.0049，偏离 > 1% 的格子 0 个。

| 偏离最大的 8 格 | RV4 µs | RV5 µs | RV5/RV4 |
|---|---|---|---|
| qwen3_35a3_dense shared_gate_up bsfp8 M=128 | 5.207 | 5.233 | 1.0049 |
| qwen3_35a3_dense shared_down mxfp8 M=2 | 1.270 | 1.267 | 0.9976 |
| qwen3_35a3_dense shared_gate_up mxfp8 M=2 | 1.549 | 1.545 | 0.9977 |
| qwen3_35a3_dense gdn_out_proj mxfp8 M=16 | 7.132 | 7.148 | 1.0023 |
| qwen3_30a3_dense wo bsfp8 M=128 | 8.786 | 8.766 | 0.9977 |
| qwen3_35a3_dense wo mxfp8 M=16 | 7.136 | 7.151 | 1.0022 |
| qwen3_30a3_dense wqkv mxfp8 M=1 | 6.503 | 6.489 | 0.9979 |
| qwen3_35a3_dense shared_gate_up mxfp8 M=64 | 4.688 | 4.678 | 0.9979 |

#### 更早提交的 MoE 表（供对照）
- RV5（1ffa72f：D2' 但没有 gather 触发，o5m，四个臂同一会话）：

| 行 | 030 | A0 (bb8a72c) | B0 (main) | RV (revert) | B0/A0 | RV/A0 | RV/B0 | RV/030 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=1 | 27.592 | 24.672 | 27.005 | 25.636 | 1.095 | 1.039 | 0.949 | 0.929 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=2 | 23.679 | 22.640 | 24.192 | 23.661 | 1.069 | 1.045 | 0.978 | 0.999 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=4 | 64.342 | 58.566 | 60.804 | 59.866 | 1.038 | 1.022 | 0.985 | 0.930 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=8 | 90.630 | 85.389 | 88.805 | 87.175 | 1.040 | 1.021 | 0.982 | 0.962 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=16 | 117.168 | 106.486 | 109.944 | 108.611 | 1.032 | 1.020 | 0.988 | 0.927 | 恢复到 ≤ bb8a72c |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=32 | 164.567 | 149.953 | 153.693 | 151.719 | 1.025 | 1.012 | 0.987 | 0.922 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=64 | 191.737 | 175.372 | 178.278 | 176.409 | 1.017 | 1.006 | 0.990 | 0.920 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=128 | 198.576 | 179.608 | 183.044 | 180.851 | 1.019 | 1.007 | 0.988 | 0.911 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=256 | 202.005 | 199.832 | 200.272 | 197.827 | 1.002 | 0.990 | 0.988 | 0.979 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=1 | 31.449 | 28.359 | 30.448 | 29.247 | 1.074 | 1.031 | 0.961 | 0.930 | **未恢复** |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=2 | 47.257 | 42.545 | 45.255 | 43.669 | 1.064 | 1.026 | 0.965 | 0.924 | **未恢复** |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=4 | 74.328 | 68.289 | 71.526 | 69.360 | 1.047 | 1.016 | 0.970 | 0.933 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=8 | 129.682 | 118.501 | 121.854 | 118.825 | 1.028 | 1.003 | 0.975 | 0.916 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=16 | 213.310 | 195.213 | 199.031 | 196.990 | 1.020 | 1.009 | 0.990 | 0.923 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=32 | 335.138 | 310.530 | 313.888 | 311.456 | 1.011 | 1.003 | 0.992 | 0.929 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=64 | 454.504 | 427.365 | 429.956 | 427.669 | 1.006 | 1.001 | 0.995 | 0.941 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=128 | 518.568 | 486.571 | 489.767 | 486.909 | 1.007 | 1.001 | 0.994 | 0.939 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=256 | 536.895 | 508.032 | 511.951 | 508.636 | 1.008 | 1.001 | 0.994 | 0.947 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=1 | 13.887 | 13.151 | 15.008 | 14.160 | 1.141 | 1.077 | 0.944 | 1.020 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=2 | 23.848 | 22.726 | 24.244 | 23.576 | 1.067 | 1.037 | 0.972 | 0.989 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=4 | 34.877 | 32.734 | 35.404 | 34.460 | 1.082 | 1.053 | 0.973 | 0.988 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=8 | 61.031 | 56.613 | 58.958 | 57.438 | 1.041 | 1.015 | 0.974 | 0.941 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=16 | 101.075 | 92.275 | 94.688 | 93.474 | 1.026 | 1.013 | 0.987 | 0.925 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=32 | 160.473 | 144.579 | 147.897 | 146.608 | 1.023 | 1.014 | 0.991 | 0.914 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=64 | 223.607 | 204.040 | 205.694 | 204.370 | 1.008 | 1.002 | 0.994 | 0.914 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=128 | 252.499 | 230.931 | 234.411 | 232.392 | 1.015 | 1.006 | 0.991 | 0.920 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=256 | 264.769 | 241.076 | 242.810 | 240.423 | 1.007 | 0.997 | 0.990 | 0.908 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=1 | 17.240 | 16.195 | 17.179 | 17.175 | 1.061 | 1.061 | 1.000 | 0.996 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=2 | 33.818 | 31.873 | 32.369 | 32.395 | 1.016 | 1.016 | 1.001 | 0.958 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=4 | 55.609 | 53.279 | 54.683 | 54.674 | 1.026 | 1.026 | 1.000 | 0.983 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=8 | 94.203 | 89.174 | 90.286 | 90.248 | 1.012 | 1.012 | 1.000 | 0.958 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=16 | 161.906 | 153.680 | 154.597 | 154.621 | 1.006 | 1.006 | 1.000 | 0.955 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=32 | 208.494 | 197.609 | 198.651 | 198.641 | 1.005 | 1.005 | 1.000 | 0.953 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=64 | 245.805 | 232.555 | 233.539 | 233.502 | 1.004 | 1.004 | 1.000 | 0.950 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=128 | 253.044 | 239.892 | 240.276 | 240.352 | 1.002 | 1.002 | 1.000 | 0.950 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=256 | 255.813 | 240.988 | 241.710 | 241.692 | 1.003 | 1.003 | 1.000 | 0.945 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=1 | 9.348 | 7.687 | 9.490 | 9.497 | 1.234 | 1.235 | 1.001 | 1.016 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=2 | 16.530 | 15.634 | 16.922 | 16.924 | 1.082 | 1.082 | 1.000 | 1.024 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=4 | 28.717 | 27.101 | 28.376 | 28.390 | 1.047 | 1.048 | 1.001 | 0.989 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=8 | 47.741 | 45.273 | 46.235 | 46.181 | 1.021 | 1.020 | 0.999 | 0.967 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=16 | 82.055 | 78.042 | 79.012 | 78.973 | 1.012 | 1.012 | 1.000 | 0.962 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=32 | 105.656 | 99.600 | 100.645 | 100.635 | 1.010 | 1.010 | 1.000 | 0.952 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=64 | 124.989 | 117.379 | 118.245 | 118.242 | 1.007 | 1.007 | 1.000 | 0.946 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=128 | 128.992 | 121.005 | 121.755 | 121.771 | 1.006 | 1.006 | 1.000 | 0.944 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=256 | 132.316 | 121.281 | 122.011 | 122.024 | 1.006 | 1.006 | 1.000 | 0.922 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=1 | 29.798 | 28.355 | 30.143 | 28.369 | 1.063 | 1.000 | 0.941 | 0.952 | 恢复到 ≤ bb8a72c |
| qwen3_30a3 fso_mxfp8_layer:layer  M=2 | 53.593 | 50.690 | 52.037 | 51.915 | 1.027 | 1.024 | 0.998 | 0.969 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=4 | 86.769 | 81.868 | 85.138 | 83.013 | 1.040 | 1.014 | 0.975 | 0.957 | 恢复到 ≤ bb8a72c |
| qwen3_30a3 fso_mxfp8_layer:layer  M=8 | 143.587 | 135.343 | 137.648 | 136.393 | 1.017 | 1.008 | 0.991 | 0.950 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=16 | 245.348 | 227.991 | 231.570 | 229.402 | 1.016 | 1.006 | 0.991 | 0.935 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=32 | 316.972 | 297.029 | 299.289 | 297.252 | 1.008 | 1.001 | 0.993 | 0.938 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=64 | 373.316 | 351.262 | 354.591 | 352.239 | 1.009 | 1.003 | 0.993 | 0.944 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=128 | 386.777 | 364.506 | 366.640 | 365.431 | 1.006 | 1.003 | 0.997 | 0.945 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=256 | 394.300 | 387.233 | 387.926 | 385.665 | 1.002 | 0.996 | 0.994 | 0.978 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=1 | 11.958 | 11.462 | 12.297 | 12.300 | 1.073 | 1.073 | 1.000 | 1.029 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=2 | 22.187 | 20.849 | 22.530 | 22.522 | 1.081 | 1.080 | 1.000 | 1.015 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=4 | 40.582 | 38.605 | 40.044 | 40.054 | 1.037 | 1.038 | 1.000 | 0.987 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=8 | 77.266 | 73.967 | 75.212 | 75.169 | 1.017 | 1.016 | 0.999 | 0.973 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=16 | 132.719 | 125.157 | 126.164 | 126.227 | 1.008 | 1.009 | 1.001 | 0.951 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=32 | 212.589 | 200.580 | 201.536 | 201.597 | 1.005 | 1.005 | 1.000 | 0.948 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=64 | 290.772 | 274.024 | 274.969 | 275.041 | 1.003 | 1.004 | 1.000 | 0.946 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=128 | 331.036 | 311.688 | 313.073 | 313.087 | 1.004 | 1.004 | 1.000 | 0.946 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=256 | 337.804 | 313.628 | 315.019 | 314.951 | 1.004 | 1.004 | 1.000 | 0.932 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=1 | 5.967 | 5.786 | 7.479 | 7.490 | 1.293 | 1.294 | 1.001 | 1.255 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=2 | 11.519 | 10.287 | 12.349 | 12.367 | 1.200 | 1.202 | 1.001 | 1.074 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=4 | 20.639 | 19.163 | 21.160 | 21.130 | 1.104 | 1.103 | 0.999 | 1.024 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=8 | 38.933 | 37.167 | 38.618 | 38.636 | 1.039 | 1.040 | 1.000 | 0.992 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=16 | 67.622 | 65.329 | 65.438 | 65.391 | 1.002 | 1.001 | 0.999 | 0.967 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=32 | 107.627 | 102.553 | 102.558 | 102.526 | 1.000 | 1.000 | 1.000 | 0.953 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=64 | 146.699 | 139.399 | 139.424 | 139.436 | 1.000 | 1.000 | 1.000 | 0.950 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=128 | 167.810 | 158.392 | 158.745 | 158.675 | 1.002 | 1.002 | 1.000 | 0.946 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=256 | 172.405 | 159.819 | 159.805 | 159.893 | 1.000 | 1.000 | 1.001 | 0.927 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=1 | 21.736 | 21.524 | 23.522 | 22.845 | 1.093 | 1.061 | 0.971 | 1.051 | **未恢复** |
| qwen3_35a3 fso_mxfp8_layer:layer  M=2 | 37.660 | 36.057 | 38.436 | 37.132 | 1.066 | 1.030 | 0.966 | 0.986 | **未恢复** |
| qwen3_35a3 fso_mxfp8_layer:layer  M=4 | 64.530 | 61.524 | 64.202 | 62.465 | 1.044 | 1.015 | 0.973 | 0.968 | 恢复到 ≤ bb8a72c |
| qwen3_35a3 fso_mxfp8_layer:layer  M=8 | 119.556 | 112.296 | 114.258 | 112.544 | 1.017 | 1.002 | 0.985 | 0.941 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=16 | 202.364 | 187.302 | 190.684 | 188.660 | 1.018 | 1.007 | 0.989 | 0.932 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=32 | 322.448 | 301.644 | 303.996 | 302.284 | 1.008 | 1.002 | 0.994 | 0.937 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=64 | 441.647 | 415.930 | 417.976 | 415.997 | 1.005 | 1.000 | 0.995 | 0.942 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=128 | 504.578 | 473.866 | 476.709 | 474.249 | 1.006 | 1.001 | 0.995 | 0.940 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=256 | 519.871 | 490.442 | 493.668 | 491.136 | 1.007 | 1.001 | 0.995 | 0.945 | — |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=8,live=1 M=8 | 22.299 | 21.253 | 23.324 | 22.510 | 1.097 | 1.059 | 0.965 | 1.009 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=32,live=1 M=32 | 22.938 | 21.442 | 23.613 | 22.800 | 1.101 | 1.063 | 0.966 | 0.994 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=64,live=1 M=64 | 23.412 | 21.583 | 23.677 | 22.730 | 1.097 | 1.053 | 0.960 | 0.971 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=64,live=16 M=64 | 203.829 | 188.210 | 191.536 | 189.550 | 1.018 | 1.007 | 0.990 | 0.930 | — |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=128,live=1 M=128 | 24.902 | 22.451 | 23.828 | 22.777 | 1.061 | 1.015 | 0.956 | 0.915 | 恢复到 ≤ bb8a72c |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=1 M=256 | 24.726 | 22.775 | 25.970 | 24.855 | 1.140 | 1.091 | 0.957 | 1.005 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=8 M=256 | 123.099 | 113.972 | 118.550 | 116.896 | 1.040 | 1.026 | 0.986 | 0.950 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=64 M=256 | 442.500 | 415.784 | 419.785 | 417.827 | 1.010 | 1.005 | 0.995 | 0.944 | — |

- RV（7e55023，o2）：

| 行 | 030 | A0 (bb8a72c) | B0 (main) | RV (revert) | B0/A0 | RV/A0 | RV/B0 | RV/030 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=1 | 27.577 | 24.673 | 27.057 | 27.834 | 1.097 | 1.128 | 1.029 | 1.009 | 慢于 main；**未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=2 | 23.674 | 22.679 | 24.204 | 24.093 | 1.067 | 1.062 | 0.995 | 1.018 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=4 | 64.362 | 58.561 | 60.793 | 60.166 | 1.038 | 1.027 | 0.990 | 0.935 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=8 | 90.595 | 85.479 | 88.737 | 88.129 | 1.038 | 1.031 | 0.993 | 0.973 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=16 | 117.218 | 106.514 | 109.849 | 109.741 | 1.031 | 1.030 | 0.999 | 0.936 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=32 | 164.614 | 149.957 | 153.691 | 153.593 | 1.025 | 1.024 | 0.999 | 0.933 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=64 | 191.739 | 175.429 | 178.206 | 177.980 | 1.016 | 1.015 | 0.999 | 0.928 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=128 | 198.502 | 179.642 | 182.962 | 182.737 | 1.018 | 1.017 | 0.999 | 0.921 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=256 | 202.089 | 199.885 | 200.320 | 203.507 | 1.002 | 1.018 | 1.016 | 1.007 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=1 | 31.442 | 28.353 | 30.477 | 29.455 | 1.075 | 1.039 | 0.966 | 0.937 | **未恢复** |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=2 | 47.262 | 42.546 | 45.280 | 44.440 | 1.064 | 1.044 | 0.981 | 0.940 | **未恢复** |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=4 | 74.351 | 68.314 | 71.542 | 70.665 | 1.047 | 1.034 | 0.988 | 0.950 | **未恢复** |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=8 | 129.632 | 118.540 | 121.849 | 121.050 | 1.028 | 1.021 | 0.993 | 0.934 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=16 | 213.321 | 195.132 | 199.012 | 198.570 | 1.020 | 1.018 | 0.998 | 0.931 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=32 | 335.121 | 310.560 | 313.953 | 313.079 | 1.011 | 1.008 | 0.997 | 0.934 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=64 | 454.520 | 427.281 | 429.925 | 429.625 | 1.006 | 1.005 | 0.999 | 0.945 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=128 | 518.585 | 486.614 | 489.935 | 489.516 | 1.007 | 1.006 | 0.999 | 0.944 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=256 | 536.912 | 507.872 | 511.945 | 511.822 | 1.008 | 1.008 | 1.000 | 0.953 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=1 | 13.891 | 13.170 | 15.023 | 14.602 | 1.141 | 1.109 | 0.972 | 1.051 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=2 | 23.862 | 22.760 | 24.251 | 24.028 | 1.066 | 1.056 | 0.991 | 1.007 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=4 | 34.888 | 32.784 | 35.385 | 35.145 | 1.079 | 1.072 | 0.993 | 1.007 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=8 | 61.034 | 56.500 | 58.935 | 58.809 | 1.043 | 1.041 | 0.998 | 0.964 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=16 | 101.077 | 92.480 | 94.711 | 94.326 | 1.024 | 1.020 | 0.996 | 0.933 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=32 | 160.468 | 144.697 | 147.917 | 147.685 | 1.022 | 1.021 | 0.998 | 0.920 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=64 | 223.652 | 204.236 | 205.712 | 206.132 | 1.007 | 1.009 | 1.002 | 0.922 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=128 | 252.602 | 230.861 | 234.378 | 234.095 | 1.015 | 1.014 | 0.999 | 0.927 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=256 | 264.679 | 241.001 | 242.868 | 243.758 | 1.008 | 1.011 | 1.004 | 0.921 | — |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=8,live=1 M=8 | 22.306 | 21.260 | 23.318 | 23.225 | 1.097 | 1.092 | 0.996 | 1.041 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=32,live=1 M=32 | 22.929 | 21.440 | 23.614 | 23.426 | 1.101 | 1.093 | 0.992 | 1.022 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=64,live=1 M=64 | 23.421 | 21.607 | 23.691 | 23.594 | 1.096 | 1.092 | 0.996 | 1.007 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=64,live=16 M=64 | 203.803 | 188.182 | 191.509 | 191.747 | 1.018 | 1.019 | 1.001 | 0.941 | — |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=128,live=1 M=128 | 24.898 | 22.484 | 23.830 | 23.581 | 1.060 | 1.049 | 0.990 | 0.947 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=1 M=256 | 24.742 | 22.791 | 25.977 | 25.584 | 1.140 | 1.123 | 0.985 | 1.034 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=8 M=256 | 123.118 | 114.011 | 118.447 | 117.927 | 1.039 | 1.034 | 0.996 | 0.958 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=64 M=256 | 442.559 | 415.862 | 419.757 | 419.534 | 1.009 | 1.009 | 0.999 | 0.948 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=1 | 11.958 | 11.464 | 12.305 | 12.307 | 1.073 | 1.074 | 1.000 | 1.029 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=2 | 22.190 | 20.871 | 22.523 | 22.528 | 1.079 | 1.079 | 1.000 | 1.015 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=4 | 40.575 | 38.613 | 40.058 | 40.041 | 1.037 | 1.037 | 1.000 | 0.987 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=8 | 77.280 | 73.948 | 75.128 | 75.292 | 1.016 | 1.018 | 1.002 | 0.974 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=16 | 132.821 | 125.157 | 126.211 | 126.187 | 1.008 | 1.008 | 1.000 | 0.950 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=32 | 212.640 | 200.517 | 201.513 | 201.529 | 1.005 | 1.005 | 1.000 | 0.948 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=64 | 290.853 | 274.081 | 274.939 | 274.987 | 1.003 | 1.003 | 1.000 | 0.945 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=128 | 331.002 | 311.689 | 313.064 | 312.995 | 1.004 | 1.004 | 1.000 | 0.946 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=256 | 337.756 | 313.577 | 314.936 | 314.954 | 1.004 | 1.004 | 1.000 | 0.932 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=1 | 5.971 | 5.792 | 7.484 | 7.487 | 1.292 | 1.293 | 1.000 | 1.254 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=2 | 11.516 | 10.285 | 12.352 | 12.364 | 1.201 | 1.202 | 1.001 | 1.074 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=4 | 20.632 | 19.156 | 21.139 | 21.146 | 1.104 | 1.104 | 1.000 | 1.025 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=8 | 38.900 | 37.190 | 38.618 | 38.589 | 1.038 | 1.038 | 0.999 | 0.992 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=16 | 67.621 | 65.403 | 65.468 | 65.462 | 1.001 | 1.001 | 1.000 | 0.968 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=32 | 107.624 | 102.532 | 102.568 | 102.627 | 1.000 | 1.001 | 1.001 | 0.954 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=64 | 146.702 | 139.406 | 139.429 | 139.439 | 1.000 | 1.000 | 1.000 | 0.950 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=128 | 167.888 | 158.505 | 158.743 | 158.725 | 1.001 | 1.001 | 1.000 | 0.945 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=256 | 172.495 | 159.837 | 159.793 | 159.837 | 1.000 | 1.000 | 1.000 | 0.927 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=1 | 21.752 | 21.531 | 23.499 | 22.939 | 1.091 | 1.065 | 0.976 | 1.055 | **未恢复** |
| qwen3_35a3 fso_mxfp8_layer:layer  M=2 | 37.665 | 36.015 | 38.438 | 38.019 | 1.067 | 1.056 | 0.989 | 1.009 | **未恢复** |
| qwen3_35a3 fso_mxfp8_layer:layer  M=4 | 64.475 | 61.454 | 64.216 | 63.748 | 1.045 | 1.037 | 0.993 | 0.989 | **未恢复** |
| qwen3_35a3 fso_mxfp8_layer:layer  M=8 | 119.520 | 112.149 | 114.370 | 114.120 | 1.020 | 1.018 | 0.998 | 0.955 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=16 | 202.452 | 187.359 | 190.656 | 190.469 | 1.018 | 1.017 | 0.999 | 0.941 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=32 | 322.525 | 301.572 | 304.112 | 304.120 | 1.008 | 1.008 | 1.000 | 0.943 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=64 | 441.761 | 415.940 | 417.916 | 418.066 | 1.005 | 1.005 | 1.000 | 0.946 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=128 | 504.643 | 474.020 | 476.734 | 477.067 | 1.006 | 1.006 | 1.001 | 0.945 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=256 | 519.888 | 490.559 | 493.680 | 494.407 | 1.006 | 1.008 | 1.001 | 0.951 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=1 | 17.218 | 16.185 | 17.183 | 17.186 | 1.062 | 1.062 | 1.000 | 0.998 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=2 | 33.843 | 31.876 | 32.394 | 32.372 | 1.016 | 1.016 | 0.999 | 0.957 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=4 | 55.552 | 53.292 | 54.664 | 54.665 | 1.026 | 1.026 | 1.000 | 0.984 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=8 | 94.214 | 89.190 | 90.245 | 90.291 | 1.012 | 1.012 | 1.001 | 0.958 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=16 | 161.892 | 153.644 | 154.599 | 154.616 | 1.006 | 1.006 | 1.000 | 0.955 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=32 | 208.416 | 197.667 | 198.461 | 198.529 | 1.004 | 1.004 | 1.000 | 0.953 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=64 | 245.798 | 232.609 | 233.560 | 233.563 | 1.004 | 1.004 | 1.000 | 0.950 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=128 | 252.974 | 239.802 | 240.363 | 240.321 | 1.002 | 1.002 | 1.000 | 0.950 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=256 | 255.817 | 240.947 | 241.607 | 241.664 | 1.003 | 1.003 | 1.000 | 0.945 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=1 | 9.340 | 7.688 | 9.499 | 9.486 | 1.236 | 1.234 | 0.999 | 1.016 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=2 | 16.525 | 15.624 | 16.927 | 16.928 | 1.083 | 1.083 | 1.000 | 1.024 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=4 | 28.728 | 27.138 | 28.387 | 28.397 | 1.046 | 1.046 | 1.000 | 0.988 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=8 | 47.711 | 45.260 | 46.268 | 46.247 | 1.022 | 1.022 | 1.000 | 0.969 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=16 | 81.977 | 78.089 | 78.997 | 78.976 | 1.012 | 1.011 | 1.000 | 0.963 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=32 | 105.639 | 99.703 | 100.610 | 100.575 | 1.009 | 1.009 | 1.000 | 0.952 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=64 | 124.918 | 117.534 | 118.217 | 118.193 | 1.006 | 1.006 | 1.000 | 0.946 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=128 | 128.863 | 121.006 | 121.829 | 121.757 | 1.007 | 1.006 | 0.999 | 0.945 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=256 | 132.262 | 121.163 | 121.976 | 122.010 | 1.007 | 1.007 | 1.000 | 0.922 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=1 | 29.838 | 28.339 | 30.168 | 29.808 | 1.065 | 1.052 | 0.988 | 0.999 | **未恢复** |
| qwen3_30a3 fso_mxfp8_layer:layer  M=2 | 53.585 | 50.705 | 52.077 | 52.253 | 1.027 | 1.031 | 1.003 | 0.975 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=4 | 86.762 | 81.840 | 85.164 | 85.105 | 1.041 | 1.040 | 0.999 | 0.981 | **未恢复** |
| qwen3_30a3 fso_mxfp8_layer:layer  M=8 | 143.567 | 135.321 | 137.790 | 137.593 | 1.018 | 1.017 | 0.999 | 0.958 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=16 | 245.296 | 227.913 | 231.503 | 231.573 | 1.016 | 1.016 | 1.000 | 0.944 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=32 | 316.877 | 297.019 | 299.240 | 299.251 | 1.007 | 1.008 | 1.000 | 0.944 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=64 | 373.423 | 351.373 | 354.600 | 354.322 | 1.009 | 1.008 | 0.999 | 0.949 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=128 | 386.771 | 364.494 | 366.609 | 366.918 | 1.006 | 1.007 | 1.001 | 0.949 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=256 | 394.371 | 387.348 | 387.866 | 390.949 | 1.001 | 1.009 | 1.008 | 0.991 | — |

- RV2（e763f94，o4）：

| 行 | 030 | A0 (bb8a72c) | B0 (main) | RV (revert) | B0/A0 | RV/A0 | RV/B0 | RV/030 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=1 | 13.891 | 13.170 | 15.014 | 14.983 | 1.140 | 1.138 | 0.998 | 1.079 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=2 | 23.862 | 22.760 | 24.244 | 24.260 | 1.065 | 1.066 | 1.001 | 1.017 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=4 | 34.888 | 32.784 | 35.400 | 35.333 | 1.080 | 1.078 | 0.998 | 1.013 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=8 | 61.034 | 56.500 | 58.944 | 59.047 | 1.043 | 1.045 | 1.002 | 0.967 | **未恢复** |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=16 | 101.077 | 92.480 | 94.734 | 94.730 | 1.024 | 1.024 | 1.000 | 0.937 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=32 | 160.468 | 144.697 | 147.920 | 147.957 | 1.022 | 1.023 | 1.000 | 0.922 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=64 | 223.652 | 204.236 | 205.663 | 205.665 | 1.007 | 1.007 | 1.000 | 0.920 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=128 | 252.602 | 230.861 | 234.266 | 234.344 | 1.015 | 1.015 | 1.000 | 0.928 | — |
| qwen3_35a3_ep2 fso_mxfp8_layer:layer  M=256 | 264.679 | 241.001 | 242.856 | 242.840 | 1.008 | 1.008 | 1.000 | 0.917 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=1 | 27.577 | 24.673 | 27.015 | 26.986 | 1.095 | 1.094 | 0.999 | 0.979 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=2 | 23.674 | 22.679 | 24.181 | 24.176 | 1.066 | 1.066 | 1.000 | 1.021 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=4 | 64.362 | 58.561 | 60.801 | 60.756 | 1.038 | 1.037 | 0.999 | 0.944 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=8 | 90.595 | 85.479 | 88.953 | 88.785 | 1.041 | 1.039 | 0.998 | 0.980 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=16 | 117.218 | 106.514 | 109.881 | 109.827 | 1.032 | 1.031 | 1.000 | 0.937 | **未恢复** |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=32 | 164.614 | 149.957 | 153.639 | 153.633 | 1.025 | 1.025 | 1.000 | 0.933 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=64 | 191.739 | 175.429 | 178.256 | 178.273 | 1.016 | 1.016 | 1.000 | 0.930 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=128 | 198.502 | 179.642 | 182.904 | 182.824 | 1.018 | 1.018 | 1.000 | 0.921 | — |
| qwen3_30a3_ep2 fso_mxfp8_layer:layer  M=256 | 202.089 | 199.885 | 200.330 | 200.142 | 1.002 | 1.001 | 0.999 | 0.990 | — |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=8,live=1 M=8 | 22.306 | 21.260 | 23.317 | 23.348 | 1.097 | 1.098 | 1.001 | 1.047 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=32,live=1 M=32 | 22.929 | 21.440 | 23.620 | 23.546 | 1.102 | 1.098 | 0.997 | 1.027 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=64,live=1 M=64 | 23.421 | 21.607 | 23.684 | 23.576 | 1.096 | 1.091 | 0.995 | 1.007 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=64,live=16 M=64 | 203.803 | 188.182 | 191.523 | 191.485 | 1.018 | 1.018 | 1.000 | 0.940 | — |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=128,live=1 M=128 | 24.898 | 22.484 | 23.828 | 23.655 | 1.060 | 1.052 | 0.993 | 0.950 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=1 M=256 | 24.742 | 22.791 | 25.996 | 25.878 | 1.141 | 1.135 | 0.995 | 1.046 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=8 M=256 | 123.118 | 114.011 | 118.605 | 118.511 | 1.040 | 1.039 | 0.999 | 0.963 | **未恢复** |
| qwen3_35a3_padded fso_mxfp8_layer:layer bucket=256,live=64 M=256 | 442.559 | 415.862 | 419.790 | 419.779 | 1.009 | 1.009 | 1.000 | 0.949 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=1 | 31.442 | 28.353 | 30.479 | 29.978 | 1.075 | 1.057 | 0.984 | 0.953 | **未恢复** |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=2 | 47.262 | 42.546 | 45.306 | 44.828 | 1.065 | 1.054 | 0.989 | 0.949 | **未恢复** |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=4 | 74.351 | 68.314 | 71.566 | 71.105 | 1.048 | 1.041 | 0.994 | 0.956 | **未恢复** |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=8 | 129.632 | 118.540 | 121.868 | 121.277 | 1.028 | 1.023 | 0.995 | 0.936 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=16 | 213.321 | 195.132 | 199.010 | 198.732 | 1.020 | 1.018 | 0.999 | 0.932 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=32 | 335.121 | 310.560 | 313.916 | 313.481 | 1.011 | 1.009 | 0.999 | 0.935 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=64 | 454.520 | 427.281 | 430.007 | 429.438 | 1.006 | 1.005 | 0.999 | 0.945 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=128 | 518.585 | 486.614 | 489.899 | 489.318 | 1.007 | 1.006 | 0.999 | 0.944 | — |
| qwen3_35a3_shared fso_mxfp8_layer_shared:layer  M=256 | 536.912 | 507.872 | 511.902 | 511.253 | 1.008 | 1.007 | 0.999 | 0.952 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=1 | 11.958 | 11.464 | 12.305 | 12.305 | 1.073 | 1.073 | 1.000 | 1.029 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=2 | 22.190 | 20.871 | 22.509 | 22.532 | 1.078 | 1.080 | 1.001 | 1.015 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=4 | 40.575 | 38.613 | 40.067 | 40.043 | 1.038 | 1.037 | 0.999 | 0.987 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=8 | 77.280 | 73.948 | 75.165 | 75.204 | 1.016 | 1.017 | 1.001 | 0.973 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=16 | 132.821 | 125.157 | 126.208 | 126.182 | 1.008 | 1.008 | 1.000 | 0.950 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=32 | 212.640 | 200.517 | 201.492 | 201.551 | 1.005 | 1.005 | 1.000 | 0.948 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=64 | 290.853 | 274.081 | 274.967 | 275.065 | 1.003 | 1.004 | 1.000 | 0.946 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=128 | 331.002 | 311.689 | 313.038 | 313.077 | 1.004 | 1.004 | 1.000 | 0.946 | — |
| qwen3_35a3 fso_mxfp8_grouped:gate_up  M=256 | 337.756 | 313.577 | 314.932 | 314.981 | 1.004 | 1.004 | 1.000 | 0.933 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=1 | 5.971 | 5.792 | 7.492 | 7.492 | 1.293 | 1.293 | 1.000 | 1.255 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=2 | 11.516 | 10.285 | 12.372 | 12.374 | 1.203 | 1.203 | 1.000 | 1.074 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=4 | 20.632 | 19.156 | 21.165 | 21.139 | 1.105 | 1.104 | 0.999 | 1.025 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=8 | 38.900 | 37.190 | 38.650 | 38.630 | 1.039 | 1.039 | 0.999 | 0.993 | **未恢复** |
| qwen3_35a3 fso_mxfp8_grouped:down  M=16 | 67.621 | 65.403 | 65.426 | 65.415 | 1.000 | 1.000 | 1.000 | 0.967 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=32 | 107.624 | 102.532 | 102.569 | 102.568 | 1.000 | 1.000 | 1.000 | 0.953 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=64 | 146.702 | 139.406 | 139.449 | 139.424 | 1.000 | 1.000 | 1.000 | 0.950 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=128 | 167.888 | 158.505 | 158.724 | 158.748 | 1.001 | 1.002 | 1.000 | 0.946 | — |
| qwen3_35a3 fso_mxfp8_grouped:down  M=256 | 172.495 | 159.837 | 159.800 | 159.801 | 1.000 | 1.000 | 1.000 | 0.926 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=1 | 21.752 | 21.531 | 23.527 | 23.438 | 1.093 | 1.089 | 0.996 | 1.078 | **未恢复** |
| qwen3_35a3 fso_mxfp8_layer:layer  M=2 | 37.665 | 36.015 | 38.454 | 38.457 | 1.068 | 1.068 | 1.000 | 1.021 | **未恢复** |
| qwen3_35a3 fso_mxfp8_layer:layer  M=4 | 64.475 | 61.454 | 64.196 | 64.220 | 1.045 | 1.045 | 1.000 | 0.996 | **未恢复** |
| qwen3_35a3 fso_mxfp8_layer:layer  M=8 | 119.520 | 112.149 | 114.400 | 114.225 | 1.020 | 1.019 | 0.998 | 0.956 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=16 | 202.452 | 187.359 | 190.701 | 190.682 | 1.018 | 1.018 | 1.000 | 0.942 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=32 | 322.525 | 301.572 | 304.042 | 304.063 | 1.008 | 1.008 | 1.000 | 0.943 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=64 | 441.761 | 415.940 | 417.965 | 417.982 | 1.005 | 1.005 | 1.000 | 0.946 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=128 | 504.643 | 474.020 | 476.707 | 476.762 | 1.006 | 1.006 | 1.000 | 0.945 | — |
| qwen3_35a3 fso_mxfp8_layer:layer  M=256 | 519.888 | 490.559 | 493.599 | 493.649 | 1.006 | 1.006 | 1.000 | 0.950 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=1 | 17.218 | 16.185 | 17.182 | 17.182 | 1.062 | 1.062 | 1.000 | 0.998 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=2 | 33.843 | 31.876 | 32.374 | 32.382 | 1.016 | 1.016 | 1.000 | 0.957 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=4 | 55.552 | 53.292 | 54.670 | 54.676 | 1.026 | 1.026 | 1.000 | 0.984 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=8 | 94.214 | 89.190 | 90.309 | 90.273 | 1.013 | 1.012 | 1.000 | 0.958 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=16 | 161.892 | 153.644 | 154.678 | 154.680 | 1.007 | 1.007 | 1.000 | 0.955 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=32 | 208.416 | 197.667 | 198.625 | 198.512 | 1.005 | 1.004 | 0.999 | 0.952 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=64 | 245.798 | 232.609 | 233.522 | 233.502 | 1.004 | 1.004 | 1.000 | 0.950 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=128 | 252.974 | 239.802 | 240.396 | 240.400 | 1.002 | 1.002 | 1.000 | 0.950 | — |
| qwen3_30a3 fso_mxfp8_grouped:gate_up  M=256 | 255.817 | 240.947 | 241.656 | 241.621 | 1.003 | 1.003 | 1.000 | 0.945 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=1 | 9.340 | 7.688 | 9.482 | 9.509 | 1.233 | 1.237 | 1.003 | 1.018 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=2 | 16.525 | 15.624 | 16.925 | 16.924 | 1.083 | 1.083 | 1.000 | 1.024 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=4 | 28.728 | 27.138 | 28.387 | 28.373 | 1.046 | 1.046 | 1.000 | 0.988 | **未恢复** |
| qwen3_30a3 fso_mxfp8_grouped:down  M=8 | 47.711 | 45.260 | 46.262 | 46.245 | 1.022 | 1.022 | 1.000 | 0.969 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=16 | 81.977 | 78.089 | 78.995 | 79.002 | 1.012 | 1.012 | 1.000 | 0.964 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=32 | 105.639 | 99.703 | 100.587 | 100.608 | 1.009 | 1.009 | 1.000 | 0.952 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=64 | 124.918 | 117.534 | 118.124 | 118.249 | 1.005 | 1.006 | 1.001 | 0.947 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=128 | 128.863 | 121.006 | 121.834 | 121.790 | 1.007 | 1.006 | 1.000 | 0.945 | — |
| qwen3_30a3 fso_mxfp8_grouped:down  M=256 | 132.262 | 121.163 | 121.984 | 122.008 | 1.007 | 1.007 | 1.000 | 0.922 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=1 | 29.838 | 28.339 | 30.171 | 30.121 | 1.065 | 1.063 | 0.998 | 1.009 | **未恢复** |
| qwen3_30a3 fso_mxfp8_layer:layer  M=2 | 53.585 | 50.705 | 52.084 | 52.027 | 1.027 | 1.026 | 0.999 | 0.971 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=4 | 86.762 | 81.840 | 85.196 | 85.222 | 1.041 | 1.041 | 1.000 | 0.982 | **未恢复** |
| qwen3_30a3 fso_mxfp8_layer:layer  M=8 | 143.567 | 135.321 | 137.745 | 137.674 | 1.018 | 1.017 | 0.999 | 0.959 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=16 | 245.296 | 227.913 | 231.520 | 231.555 | 1.016 | 1.016 | 1.000 | 0.944 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=32 | 316.877 | 297.019 | 299.324 | 299.300 | 1.008 | 1.008 | 1.000 | 0.945 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=64 | 373.423 | 351.373 | 354.509 | 354.635 | 1.009 | 1.009 | 1.000 | 0.950 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=128 | 386.771 | 364.494 | 366.600 | 366.474 | 1.006 | 1.005 | 1.000 | 0.948 | — |
| qwen3_30a3 fso_mxfp8_layer:layer  M=256 | 394.371 | 387.348 | 387.904 | 387.762 | 1.001 | 1.001 | 1.000 | 0.983 | — |

## 附录：改动 kernel 的 wait 前 SASS 全表

由 `runs/perf/t5_revert/prewait/hand_prewait_slice.py` 从本分支构建的 cubin 直接生成（`cuobjdump -sass`，CUDA 13.0），每条读、参数读、prefetch、分支后面标了类别和地址来源。

<details><summary>展开：21 个改动 cubin 里每个函数在 wait 之前可能执行的全部 SASS 指令（1875 行；相同的函数体只列一次）</summary>

```text
## dense_mxfp8_bf16_16x128_sm120.cubin :: kernel_cutlass__dense_mxfp8_bf16_16x128_kernel_CopyAtom_ThrID10_TVLayoutSrc1102401_TVLayoutDst1102401_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1819201_TVLayoutDst181920_1
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4, #17:0x1b8/4
- allowed weight tensors: none; pdl param p+0x1b8(#17); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (41, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R19, SR_TID.X
    0x0020  S2UR UR16, SR_CgaCtaId
    0x0030  UMOV UR4, 0x400
    0x0040  BSSY.RECONVERGENT B0, 0x240
    0x0050  S2R R0, SR_CTAID.X
    0x0060  ULEA UR16, UR16, UR4, 0x18
    0x0070  ISETP.NE.U32.AND P0, PT, R19, RZ, PT
    0x0080  @P0 BRA 0x230
    0x0090  LDCU.64 UR8, c[0x0][0x348]   <- PARAM_READ (DRV:0x348)
    0x00a0  UMOV UR5, 0x1
    0x00b0  UMOV UR4, 0x80
    0x00c0  UIADD3 UR10, UPT, UPT, -UR5, 0x100000, URZ
    0x00d0  USHF.L.U32 UR11, UR10, 0xb, URZ
    0x00e0  USHF.L.U32 UR10, UR10, 0x1, URZ
    0x00f0  UIADD3 UR4, UPT, UPT, -UR4, 0x100000, URZ
    0x0100  USHF.L.U32 UR5, UR4, 0xb, URZ
    0x0110  USHF.L.U32 UR4, UR4, 0x1, URZ
    0x0120  UIADD3.64 UR6, UPT, UPT, UR8, 0xc0, URZ
    0x0130  UTMACCTL.PF [UR8]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0140  UTMACCTL.PF [UR6]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0150  FENCE.VIEW.ASYNC.S
    0x0160  SYNCS.EXCH.64 URZ, [UR16+0xdf80], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0170  SYNCS.EXCH.64 URZ, [UR16+0xdf88], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0180  SYNCS.EXCH.64 URZ, [UR16+0xdf90], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0190  SYNCS.EXCH.64 URZ, [UR16+0xdf98], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01a0  SYNCS.EXCH.64 URZ, [UR16+0xdfa0], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01b0  SYNCS.EXCH.64 URZ, [UR16+0xdfa8], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01c0  SYNCS.EXCH.64 URZ, [UR16+0xdfb0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01d0  SYNCS.EXCH.64 URZ, [UR16+0xdfb8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01e0  SYNCS.EXCH.64 URZ, [UR16+0xdfc0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01f0  SYNCS.EXCH.64 URZ, [UR16+0xdfc8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0200  SYNCS.EXCH.64 URZ, [UR16+0xdfd0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0210  SYNCS.EXCH.64 URZ, [UR16+0xdfd8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0220  NOP
    0x0230  BSYNC.RECONVERGENT B0
    0x0240  LDCU UR4, c[0x0][0x538]   <- PARAM_READ (P#17:I)
    0x0250  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0260  BAR.SYNC.DEFER_BLOCKING 0x0
    0x0270  BRA.U !UP0, 0x2a0   <- BRANCH (pred <- P#17:I)
    0x0280  ACQBULK

## dense_mxfp8_bf16_16x128_sm120.cubin :: kernel_cutlass__dense_mxfp8_bf16_16x128_kernel_CopyAtom_ThrID10_TVLayoutSrc1102401_TVLayoutDst1102401_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1819201_TVLayoutDst181920_0
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4, #17:0x1b8/4
- allowed weight tensors: none; pdl param p+0x1b8(#17); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_mxfp8_bf16_16x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_bf16_16x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1204801_TVLayoutDst1204801_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1819201_TVLayoutDst1819201_1
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4, #17:0x1b8/4
- allowed weight tensors: none; pdl param p+0x1b8(#17); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (45, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R12, SR_TID.X
    0x0020  S2UR UR4, SR_CgaCtaId
    0x0030  UMOV UR28, 0x400
    0x0040  BSSY.RECONVERGENT B0, 0x280
    0x0050  S2R R0, SR_CTAID.X
    0x0060  ULEA UR28, UR4, UR28, 0x18
    0x0070  ISETP.NE.U32.AND P0, PT, R12, RZ, PT
    0x0080  @P0 BRA 0x270
    0x0090  LDCU.64 UR4, c[0x0][0x348]   <- PARAM_READ (DRV:0x348)
    0x00a0  UMOV UR6, 0x1
    0x00b0  UMOV UR10, 0x40
    0x00c0  UIADD3 UR6, UPT, UPT, -UR6, 0x100000, URZ
    0x00d0  USHF.L.U32 UR7, UR6, 0xb, URZ
    0x00e0  USHF.L.U32 UR6, UR6, 0x1, URZ
    0x00f0  UIADD3.64 UR8, UPT, UPT, UR4, 0xc0, URZ
    0x0100  UTMACCTL.PF [UR4]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0110  UTMACCTL.PF [UR8]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0120  FENCE.VIEW.ASYNC.S
    0x0130  SYNCS.EXCH.64 URZ, [UR28+0x14c00], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x0140  UIADD3 UR4, UPT, UPT, -UR10, 0x100000, URZ
    0x0150  USHF.L.U32 UR5, UR4, 0xb, URZ
    0x0160  USHF.L.U32 UR4, UR4, 0x1, URZ
    0x0170  SYNCS.EXCH.64 URZ, [UR28+0x14c08], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x0180  SYNCS.EXCH.64 URZ, [UR28+0x14c10], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x0190  SYNCS.EXCH.64 URZ, [UR28+0x14c18], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x01a0  SYNCS.EXCH.64 URZ, [UR28+0x14c20], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x01b0  SYNCS.EXCH.64 URZ, [UR28+0x14c28], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x01c0  SYNCS.EXCH.64 URZ, [UR28+0x14c30], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x01d0  SYNCS.EXCH.64 URZ, [UR28+0x14c38], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x01e0  SYNCS.EXCH.64 URZ, [UR28+0x14c40], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01f0  SYNCS.EXCH.64 URZ, [UR28+0x14c48], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0200  SYNCS.EXCH.64 URZ, [UR28+0x14c50], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0210  SYNCS.EXCH.64 URZ, [UR28+0x14c58], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0220  SYNCS.EXCH.64 URZ, [UR28+0x14c60], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0230  SYNCS.EXCH.64 URZ, [UR28+0x14c68], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0240  SYNCS.EXCH.64 URZ, [UR28+0x14c70], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0250  SYNCS.EXCH.64 URZ, [UR28+0x14c78], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0260  NOP
    0x0270  BSYNC.RECONVERGENT B0
    0x0280  LDCU UR4, c[0x0][0x538]   <- PARAM_READ (P#17:I)
    0x0290  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x02a0  BAR.SYNC.DEFER_BLOCKING 0x0
    0x02b0  BRA.U !UP0, 0x2e0   <- BRANCH (pred <- P#17:I)
    0x02c0  ACQBULK

## dense_mxfp8_bf16_16x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_bf16_16x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1204801_TVLayoutDst1204801_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1819201_TVLayoutDst1819201_0
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4, #17:0x1b8/4
- allowed weight tensors: none; pdl param p+0x1b8(#17); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_mxfp8_bf16_32x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_bf16_32x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1204801_TVLayoutDst1204801_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst1409601_1
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4, #17:0x1b8/4
- allowed weight tensors: none; pdl param p+0x1b8(#17); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (41, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R0, SR_TID.X
    0x0020  S2UR UR16, SR_CgaCtaId
    0x0030  UMOV UR4, 0x400
    0x0040  BSSY.RECONVERGENT B0, 0x240
    0x0050  S2R R2, SR_CTAID.X
    0x0060  ULEA UR16, UR16, UR4, 0x18
    0x0070  ISETP.NE.U32.AND P0, PT, R0, RZ, PT
    0x0080  @P0 BRA 0x230
    0x0090  LDCU.64 UR8, c[0x0][0x348]   <- PARAM_READ (DRV:0x348)
    0x00a0  UMOV UR5, 0x1
    0x00b0  UMOV UR4, 0x80
    0x00c0  UIADD3 UR10, UPT, UPT, -UR5, 0x100000, URZ
    0x00d0  USHF.L.U32 UR11, UR10, 0xb, URZ
    0x00e0  USHF.L.U32 UR10, UR10, 0x1, URZ
    0x00f0  UIADD3 UR4, UPT, UPT, -UR4, 0x100000, URZ
    0x0100  USHF.L.U32 UR5, UR4, 0xb, URZ
    0x0110  USHF.L.U32 UR4, UR4, 0x1, URZ
    0x0120  UIADD3.64 UR6, UPT, UPT, UR8, 0xc0, URZ
    0x0130  UTMACCTL.PF [UR8]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0140  UTMACCTL.PF [UR6]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0150  FENCE.VIEW.ASYNC.S
    0x0160  SYNCS.EXCH.64 URZ, [UR16+0x9480], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0170  SYNCS.EXCH.64 URZ, [UR16+0x9488], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0180  SYNCS.EXCH.64 URZ, [UR16+0x9490], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0190  SYNCS.EXCH.64 URZ, [UR16+0x9498], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01a0  SYNCS.EXCH.64 URZ, [UR16+0x94a0], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01b0  SYNCS.EXCH.64 URZ, [UR16+0x94a8], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01c0  SYNCS.EXCH.64 URZ, [UR16+0x94b0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01d0  SYNCS.EXCH.64 URZ, [UR16+0x94b8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01e0  SYNCS.EXCH.64 URZ, [UR16+0x94c0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01f0  SYNCS.EXCH.64 URZ, [UR16+0x94c8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0200  SYNCS.EXCH.64 URZ, [UR16+0x94d0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0210  SYNCS.EXCH.64 URZ, [UR16+0x94d8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0220  NOP
    0x0230  BSYNC.RECONVERGENT B0
    0x0240  LDCU UR4, c[0x0][0x538]   <- PARAM_READ (P#17:I)
    0x0250  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0260  BAR.SYNC.DEFER_BLOCKING 0x0
    0x0270  BRA.U !UP0, 0x2a0   <- BRANCH (pred <- P#17:I)
    0x0280  ACQBULK

## dense_mxfp8_bf16_32x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_bf16_32x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1204801_TVLayoutDst1204801_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst1409601_0
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4, #17:0x1b8/4
- allowed weight tensors: none; pdl param p+0x1b8(#17); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_mxfp8_bf16_64x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_bf16_64x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst1409601_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst1409601_1
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4, #17:0x1b8/4
- allowed weight tensors: none; pdl param p+0x1b8(#17); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (37, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R2, SR_TID.X
    0x0020  S2UR UR12, SR_CgaCtaId
    0x0030  UMOV UR4, 0x400
    0x0040  BSSY.RECONVERGENT B0, 0x200
    0x0050  S2R R3, SR_CTAID.X
    0x0060  ULEA UR12, UR12, UR4, 0x18
    0x0070  ISETP.NE.U32.AND P0, PT, R2, RZ, PT
    0x0080  @P0 BRA 0x1f0
    0x0090  LDCU.64 UR8, c[0x0][0x348]   <- PARAM_READ (DRV:0x348)
    0x00a0  UMOV UR5, 0x1
    0x00b0  UMOV UR4, 0x80
    0x00c0  UIADD3 UR10, UPT, UPT, -UR5, 0x100000, URZ
    0x00d0  USHF.L.U32 UR11, UR10, 0xb, URZ
    0x00e0  USHF.L.U32 UR10, UR10, 0x1, URZ
    0x00f0  UIADD3 UR4, UPT, UPT, -UR4, 0x100000, URZ
    0x0100  USHF.L.U32 UR5, UR4, 0xb, URZ
    0x0110  USHF.L.U32 UR4, UR4, 0x1, URZ
    0x0120  UIADD3.64 UR6, UPT, UPT, UR8, 0xc0, URZ
    0x0130  UTMACCTL.PF [UR8]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0140  UTMACCTL.PF [UR6]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0150  FENCE.VIEW.ASYNC.S
    0x0160  SYNCS.EXCH.64 URZ, [UR12+0x8400], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0170  SYNCS.EXCH.64 URZ, [UR12+0x8408], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0180  SYNCS.EXCH.64 URZ, [UR12+0x8410], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0190  SYNCS.EXCH.64 URZ, [UR12+0x8418], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01a0  SYNCS.EXCH.64 URZ, [UR12+0x8420], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01b0  SYNCS.EXCH.64 URZ, [UR12+0x8428], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01c0  SYNCS.EXCH.64 URZ, [UR12+0x8430], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01d0  SYNCS.EXCH.64 URZ, [UR12+0x8438], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01e0  NOP
    0x01f0  BSYNC.RECONVERGENT B0
    0x0200  LDCU UR4, c[0x0][0x538]   <- PARAM_READ (P#17:I)
    0x0210  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0220  BAR.SYNC.DEFER_BLOCKING 0x0
    0x0230  BRA.U !UP0, 0x260   <- BRANCH (pred <- P#17:I)
    0x0240  ACQBULK

## dense_mxfp8_bf16_64x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_bf16_64x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst1409601_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst1409601_0
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4, #17:0x1b8/4
- allowed weight tensors: none; pdl param p+0x1b8(#17); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_mxfp8_quant_16x128_sm120.cubin :: kernel_cutlass__dense_mxfp8_quant_16x128_kernel_CopyAtom_ThrID10_TVLayoutSrc1102401_TVLayoutDst1102401_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1819201_TVLayoutDst18192_1
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4
- allowed weight tensors: none; pdl param p+0x1b4(#16); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (41, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R18, SR_TID.X
    0x0020  S2UR UR16, SR_CgaCtaId
    0x0030  UMOV UR4, 0x400
    0x0040  BSSY.RECONVERGENT B0, 0x240
    0x0050  S2R R0, SR_CTAID.X
    0x0060  ULEA UR16, UR16, UR4, 0x18
    0x0070  ISETP.NE.U32.AND P0, PT, R18, RZ, PT
    0x0080  @P0 BRA 0x230
    0x0090  LDCU.64 UR8, c[0x0][0x348]   <- PARAM_READ (DRV:0x348)
    0x00a0  UMOV UR5, 0x1
    0x00b0  UMOV UR4, 0x80
    0x00c0  UIADD3 UR10, UPT, UPT, -UR5, 0x100000, URZ
    0x00d0  USHF.L.U32 UR11, UR10, 0xb, URZ
    0x00e0  USHF.L.U32 UR10, UR10, 0x1, URZ
    0x00f0  UIADD3 UR4, UPT, UPT, -UR4, 0x100000, URZ
    0x0100  USHF.L.U32 UR5, UR4, 0xb, URZ
    0x0110  USHF.L.U32 UR4, UR4, 0x1, URZ
    0x0120  UIADD3.64 UR6, UPT, UPT, UR8, 0xc0, URZ
    0x0130  UTMACCTL.PF [UR8]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0140  UTMACCTL.PF [UR6]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0150  FENCE.VIEW.ASYNC.S
    0x0160  SYNCS.EXCH.64 URZ, [UR16+0xdf80], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0170  SYNCS.EXCH.64 URZ, [UR16+0xdf88], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0180  SYNCS.EXCH.64 URZ, [UR16+0xdf90], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0190  SYNCS.EXCH.64 URZ, [UR16+0xdf98], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01a0  SYNCS.EXCH.64 URZ, [UR16+0xdfa0], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01b0  SYNCS.EXCH.64 URZ, [UR16+0xdfa8], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01c0  SYNCS.EXCH.64 URZ, [UR16+0xdfb0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01d0  SYNCS.EXCH.64 URZ, [UR16+0xdfb8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01e0  SYNCS.EXCH.64 URZ, [UR16+0xdfc0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01f0  SYNCS.EXCH.64 URZ, [UR16+0xdfc8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0200  SYNCS.EXCH.64 URZ, [UR16+0xdfd0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0210  SYNCS.EXCH.64 URZ, [UR16+0xdfd8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0220  NOP
    0x0230  BSYNC.RECONVERGENT B0
    0x0240  LDCU UR4, c[0x0][0x534]   <- PARAM_READ (P#16:I)
    0x0250  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0260  BAR.SYNC.DEFER_BLOCKING 0x0
    0x0270  BRA.U !UP0, 0x2a0   <- BRANCH (pred <- P#16:I)
    0x0280  ACQBULK

## dense_mxfp8_quant_16x128_sm120.cubin :: kernel_cutlass__dense_mxfp8_quant_16x128_kernel_CopyAtom_ThrID10_TVLayoutSrc1102401_TVLayoutDst1102401_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1819201_TVLayoutDst18192_0
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4
- allowed weight tensors: none; pdl param p+0x1b4(#16); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_mxfp8_quant_16x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_quant_16x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1204801_TVLayoutDst1204801_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1819201_TVLayoutDst181920_1
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4
- allowed weight tensors: none; pdl param p+0x1b4(#16); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (45, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R12, SR_TID.X
    0x0020  S2UR UR4, SR_CgaCtaId
    0x0030  UMOV UR28, 0x400
    0x0040  BSSY.RECONVERGENT B0, 0x280
    0x0050  S2R R0, SR_CTAID.X
    0x0060  ULEA UR28, UR4, UR28, 0x18
    0x0070  ISETP.NE.U32.AND P0, PT, R12, RZ, PT
    0x0080  @P0 BRA 0x270
    0x0090  LDCU.64 UR4, c[0x0][0x348]   <- PARAM_READ (DRV:0x348)
    0x00a0  UMOV UR6, 0x1
    0x00b0  UMOV UR10, 0x40
    0x00c0  UIADD3 UR6, UPT, UPT, -UR6, 0x100000, URZ
    0x00d0  USHF.L.U32 UR7, UR6, 0xb, URZ
    0x00e0  USHF.L.U32 UR6, UR6, 0x1, URZ
    0x00f0  UIADD3.64 UR8, UPT, UPT, UR4, 0xc0, URZ
    0x0100  UTMACCTL.PF [UR4]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0110  UTMACCTL.PF [UR8]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0120  FENCE.VIEW.ASYNC.S
    0x0130  SYNCS.EXCH.64 URZ, [UR28+0x14c00], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x0140  UIADD3 UR4, UPT, UPT, -UR10, 0x100000, URZ
    0x0150  USHF.L.U32 UR5, UR4, 0xb, URZ
    0x0160  USHF.L.U32 UR4, UR4, 0x1, URZ
    0x0170  SYNCS.EXCH.64 URZ, [UR28+0x14c08], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x0180  SYNCS.EXCH.64 URZ, [UR28+0x14c10], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x0190  SYNCS.EXCH.64 URZ, [UR28+0x14c18], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x01a0  SYNCS.EXCH.64 URZ, [UR28+0x14c20], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x01b0  SYNCS.EXCH.64 URZ, [UR28+0x14c28], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x01c0  SYNCS.EXCH.64 URZ, [UR28+0x14c30], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x01d0  SYNCS.EXCH.64 URZ, [UR28+0x14c38], UR6   <- MBARRIER_INIT (addr/guard <- SR)
    0x01e0  SYNCS.EXCH.64 URZ, [UR28+0x14c40], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01f0  SYNCS.EXCH.64 URZ, [UR28+0x14c48], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0200  SYNCS.EXCH.64 URZ, [UR28+0x14c50], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0210  SYNCS.EXCH.64 URZ, [UR28+0x14c58], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0220  SYNCS.EXCH.64 URZ, [UR28+0x14c60], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0230  SYNCS.EXCH.64 URZ, [UR28+0x14c68], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0240  SYNCS.EXCH.64 URZ, [UR28+0x14c70], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0250  SYNCS.EXCH.64 URZ, [UR28+0x14c78], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0260  NOP
    0x0270  BSYNC.RECONVERGENT B0
    0x0280  LDCU UR4, c[0x0][0x534]   <- PARAM_READ (P#16:I)
    0x0290  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x02a0  BAR.SYNC.DEFER_BLOCKING 0x0
    0x02b0  BRA.U !UP0, 0x2e0   <- BRANCH (pred <- P#16:I)
    0x02c0  ACQBULK

## dense_mxfp8_quant_16x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_quant_16x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1204801_TVLayoutDst1204801_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1819201_TVLayoutDst181920_0
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4
- allowed weight tensors: none; pdl param p+0x1b4(#16); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_mxfp8_quant_32x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_quant_32x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1204801_TVLayoutDst1204801_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst140960_1
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4
- allowed weight tensors: none; pdl param p+0x1b4(#16); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (41, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R0, SR_TID.X
    0x0020  S2UR UR16, SR_CgaCtaId
    0x0030  UMOV UR4, 0x400
    0x0040  BSSY.RECONVERGENT B0, 0x240
    0x0050  S2R R2, SR_CTAID.X
    0x0060  ULEA UR16, UR16, UR4, 0x18
    0x0070  ISETP.NE.U32.AND P0, PT, R0, RZ, PT
    0x0080  @P0 BRA 0x230
    0x0090  LDCU.64 UR8, c[0x0][0x348]   <- PARAM_READ (DRV:0x348)
    0x00a0  UMOV UR5, 0x1
    0x00b0  UMOV UR4, 0x80
    0x00c0  UIADD3 UR10, UPT, UPT, -UR5, 0x100000, URZ
    0x00d0  USHF.L.U32 UR11, UR10, 0xb, URZ
    0x00e0  USHF.L.U32 UR10, UR10, 0x1, URZ
    0x00f0  UIADD3 UR4, UPT, UPT, -UR4, 0x100000, URZ
    0x0100  USHF.L.U32 UR5, UR4, 0xb, URZ
    0x0110  USHF.L.U32 UR4, UR4, 0x1, URZ
    0x0120  UIADD3.64 UR6, UPT, UPT, UR8, 0xc0, URZ
    0x0130  UTMACCTL.PF [UR8]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0140  UTMACCTL.PF [UR6]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0150  FENCE.VIEW.ASYNC.S
    0x0160  SYNCS.EXCH.64 URZ, [UR16+0x9480], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0170  SYNCS.EXCH.64 URZ, [UR16+0x9488], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0180  SYNCS.EXCH.64 URZ, [UR16+0x9490], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0190  SYNCS.EXCH.64 URZ, [UR16+0x9498], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01a0  SYNCS.EXCH.64 URZ, [UR16+0x94a0], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01b0  SYNCS.EXCH.64 URZ, [UR16+0x94a8], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01c0  SYNCS.EXCH.64 URZ, [UR16+0x94b0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01d0  SYNCS.EXCH.64 URZ, [UR16+0x94b8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01e0  SYNCS.EXCH.64 URZ, [UR16+0x94c0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01f0  SYNCS.EXCH.64 URZ, [UR16+0x94c8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0200  SYNCS.EXCH.64 URZ, [UR16+0x94d0], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0210  SYNCS.EXCH.64 URZ, [UR16+0x94d8], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x0220  NOP
    0x0230  BSYNC.RECONVERGENT B0
    0x0240  LDCU UR4, c[0x0][0x534]   <- PARAM_READ (P#16:I)
    0x0250  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0260  BAR.SYNC.DEFER_BLOCKING 0x0
    0x0270  BRA.U !UP0, 0x2a0   <- BRANCH (pred <- P#16:I)
    0x0280  ACQBULK

## dense_mxfp8_quant_32x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_quant_32x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1204801_TVLayoutDst1204801_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst140960_0
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4
- allowed weight tensors: none; pdl param p+0x1b4(#16); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_mxfp8_quant_64x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_quant_64x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst1409601_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst140960_1
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4
- allowed weight tensors: none; pdl param p+0x1b4(#16); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (37, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R5, SR_TID.X
    0x0020  S2UR UR12, SR_CgaCtaId
    0x0030  UMOV UR4, 0x400
    0x0040  BSSY.RECONVERGENT B0, 0x200
    0x0050  S2R R0, SR_CTAID.X
    0x0060  ULEA UR12, UR12, UR4, 0x18
    0x0070  ISETP.NE.U32.AND P0, PT, R5, RZ, PT
    0x0080  @P0 BRA 0x1f0
    0x0090  LDCU.64 UR8, c[0x0][0x348]   <- PARAM_READ (DRV:0x348)
    0x00a0  UMOV UR5, 0x1
    0x00b0  UMOV UR4, 0x80
    0x00c0  UIADD3 UR10, UPT, UPT, -UR5, 0x100000, URZ
    0x00d0  USHF.L.U32 UR11, UR10, 0xb, URZ
    0x00e0  USHF.L.U32 UR10, UR10, 0x1, URZ
    0x00f0  UIADD3 UR4, UPT, UPT, -UR4, 0x100000, URZ
    0x0100  USHF.L.U32 UR5, UR4, 0xb, URZ
    0x0110  USHF.L.U32 UR4, UR4, 0x1, URZ
    0x0120  UIADD3.64 UR6, UPT, UPT, UR8, 0xc0, URZ
    0x0130  UTMACCTL.PF [UR8]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0140  UTMACCTL.PF [UR6]   <- DESC_PREFETCH (addr/guard <- DRV:0x348)
    0x0150  FENCE.VIEW.ASYNC.S
    0x0160  SYNCS.EXCH.64 URZ, [UR12+0x8400], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0170  SYNCS.EXCH.64 URZ, [UR12+0x8408], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0180  SYNCS.EXCH.64 URZ, [UR12+0x8410], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x0190  SYNCS.EXCH.64 URZ, [UR12+0x8418], UR10   <- MBARRIER_INIT (addr/guard <- SR)
    0x01a0  SYNCS.EXCH.64 URZ, [UR12+0x8420], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01b0  SYNCS.EXCH.64 URZ, [UR12+0x8428], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01c0  SYNCS.EXCH.64 URZ, [UR12+0x8430], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01d0  SYNCS.EXCH.64 URZ, [UR12+0x8438], UR4   <- MBARRIER_INIT (addr/guard <- SR)
    0x01e0  NOP
    0x01f0  BSYNC.RECONVERGENT B0
    0x0200  LDCU UR4, c[0x0][0x534]   <- PARAM_READ (P#16:I)
    0x0210  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0220  BAR.SYNC.DEFER_BLOCKING 0x0
    0x0230  BRA.U !UP0, 0x260   <- BRANCH (pred <- P#16:I)
    0x0240  ACQBULK

## dense_mxfp8_quant_64x64_sm120.cubin :: kernel_cutlass__dense_mxfp8_quant_64x64_kernel_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst1409601_Valuetypei8_tensor00odiv1281110_CopyAtom_ThrID10_TVLayoutSrc1409601_TVLayoutDst140960_0
- params (ordinal: offset/size): #0:0x0/128, #1:0x80/8, #2:0xc0/128, #3:0x140/8, #4:0x148/16, #5:0x158/16, #6:0x168/16, #7:0x178/16, #8:0x188/16, #9:0x198/4, #10:0x19c/4, #11:0x1a0/4, #12:0x1a4/4, #13:0x1a8/4, #14:0x1ac/4, #15:0x1b0/4, #16:0x1b4/4
- allowed weight tensors: none; pdl param p+0x1b4(#16); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_smallm_bf16x_m16_rt1_sm120.cubin :: kernel_cutlass__dense_smallm_bf16x_m16_rt1_kernel_tensorptri64gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641_1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4, #12:0x78/4
- allowed weight tensors: [1, 2]; pdl param p+0x78(#12); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (151, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2UR UR11, SR_CTAID.Y
    0x0020  LDCU UR17, c[0x0][0x3e0]   <- PARAM_READ (P#6:I)
    0x0030  S2R R60, SR_TID.X
    0x0040  UMOV UR5, 0x400
    0x0050  LDCU UR10, c[0x0][0x370]   <- PARAM_READ (DRV:0x370)
    0x0060  S2UR UR4, SR_CgaCtaId
    0x0070  USHF.L.U32 UR11, UR11, 0x4, URZ
    0x0080  UIADD3 UR17, UPT, UPT, -UR11, UR17, URZ
    0x0090  UISETP.GE.AND UP0, UPT, UR17, 0x1, UPT
    0x00a0  ULEA UR4, UR4, UR5, 0x18
    0x00b0  BRA.U !UP0, 0xaa90   <- BRANCH (pred <- P#6:I,SR)
    0x00c0  LDC R46, c[0x0][0x3e8]   <- PARAM_READ (P#8:I)
    0x00d0  LDCU.64 UR12, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x00e0  SHF.R.U32.HI R0, RZ, 0x5, R60
    0x00f0  LOP3.LUT R61, R60, 0x1f, RZ, 0xc0, !PT
    0x0100  UVIMNMX.S32 UR5, UR17, 0x10, UPT
    0x0110  UIADD3 UR8, UPT, UPT, UR4, 0x8200, URZ
    0x0120  S2UR UR6, SR_CTAID.X
    0x0130  LDC R5, c[0x0][0x3e4]   <- PARAM_READ (P#7:I)
    0x0140  SHF.R.S32.HI R63, RZ, 0x5, R46
    0x0150  ISETP.GT.AND P0, PT, R63, 0x40, PT
    0x0160  MOV R112, UR6
    0x0170  SHF.R.S32.HI R25, RZ, 0x4, R5
    0x0180  @P0 BRA 0x4df0
    0x0190  IADD3 R3, PT, PT, -R0, R63, RZ
    0x01a0  IADD3 R2, PT, PT, R3.reuse, 0x7, RZ
    0x01b0  ISETP.GT.AND P0, PT, R3, RZ, PT
    0x01c0  SHF.R.S32.HI R2, RZ, 0x3, R2
    0x01d0  SEL R33, R2, RZ, P0
    0x01e0  ISETP.GE.AND P0, PT, R33, 0x1, PT
    0x01f0  ISETP.GE.OR P0, PT, R112, R25, !P0
    0x0200  @P0 BRA 0x870
    0x0210  LDCU.64 UR14, c[0x0][0x390]   <- PARAM_READ (P#1:T)
    0x0220  SHF.R.U32.HI R3, RZ, 0x2, R61
    0x0230  IMAD.SHL.U32 R6, R60, 0x8, RZ
    0x0240  SHF.R.U32.HI R2, RZ, 0x7, R60
    0x0250  LDCU.64 UR6, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0x0260  MOV R7, RZ
    0x0270  IMAD R3, R112, 0x10, R3
    0x0280  LOP3.LUT R9, R6, 0x18, RZ, 0xc0, !PT
    0x0290  SHF.R.S32.HI R20, RZ, 0x1f, R5
    0x02a0  LOP3.LUT R6, R3, 0x8, R6, 0xf8, !PT
    0x02b0  LOP3.LUT R8, R9, 0xe0, R60, 0xf8, !PT
    0x02c0  MOV R9, RZ
    0x02d0  ISETP.GE.U32.AND P1, PT, R33, 0x8, PT
    0x02e0  IMAD.WIDE.U32 R6, R2, R5, R6
    0x02f0  SHF.R.S32.HI R36, RZ, 0x1f, R46
    0x0300  IADD.64 R8, R8, UR14
    0x0310  IMAD R2, R20, R2, RZ
    0x0320  LEA R34, P0, R6, UR6, 0x2
    0x0330  IMAD R36, R36, R3, RZ
    0x0340  IMAD.WIDE.U32 R8, R3, R46, R8
    0x0350  IADD3 R2, PT, PT, R7, R2, RZ
    0x0360  IADD3 R37, PT, PT, R9, R36, RZ
    0x0370  LEA.HI.X R35, R6, UR7, R2, 0x2, P0
    0x0380  MOV R36, R8
    0x0390  @!P1 BRA 0x5b0
    0x03a0  IMAD.WIDE R8, R5.reuse, 0x8, R34
    0x03b0  LDG.E.NA.64.CONSTANT R110, desc[UR12][R36.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x03c0  IMAD.WIDE R2, R46, 0x8, R36
    0x03d0  LDG.E.CONSTANT R34, desc[UR12][R34.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x03e0  IMAD.WIDE R30, R5.reuse, 0x8, R8
    0x03f0  LDG.E.CONSTANT R32, desc[UR12][R8.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0400  LDG.E.NA.64.CONSTANT R106, desc[UR12][R36.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0410  IMAD.WIDE R28, R5, 0x8, R30
    0x0420  LDG.E.CONSTANT R30, desc[UR12][R30.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0430  IMAD.WIDE R26, R5, 0x8, R28
    0x0440  LDG.E.NA.64.CONSTANT R98, desc[UR12][R36.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0450  LDG.E.CONSTANT R28, desc[UR12][R28.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0460  IMAD.WIDE R6, R5, 0x8, R26
    0x0470  LDG.E.CONSTANT R26, desc[UR12][R26.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0480  IMAD.WIDE R22, R5, 0x8, R6
    0x0490  LDG.E.CONSTANT R24, desc[UR12][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x04a0  LDG.E.NA.64.CONSTANT R94, desc[UR12][R36.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04b0  IMAD.WIDE R20, R5, 0x8, R22
    0x04c0  LDG.E.CONSTANT R22, desc[UR12][R22.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x04d0  LDG.E.CONSTANT R20, desc[UR12][R20.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x04e0  LDG.E.NA.64.CONSTANT R90, desc[UR12][R36.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04f0  LDG.E.NA.64.CONSTANT R86, desc[UR12][R36.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0500  LDG.E.NA.64.CONSTANT R82, desc[UR12][R36.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0510  LDG.E.NA.64.CONSTANT R102, desc[UR12][R36.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0520  LDG.E.NA.64.CONSTANT R108, desc[UR12][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0530  LDG.E.NA.64.CONSTANT R104, desc[UR12][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0540  LDG.E.NA.64.CONSTANT R96, desc[UR12][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0550  LDG.E.NA.64.CONSTANT R92, desc[UR12][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0560  LDG.E.NA.64.CONSTANT R88, desc[UR12][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0570  LDG.E.NA.64.CONSTANT R84, desc[UR12][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0580  LDG.E.NA.64.CONSTANT R80, desc[UR12][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0590  LDG.E.NA.64.CONSTANT R100, desc[UR12][R2.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x05a0  BRA 0x870
    0x05b0  ISETP.GE.U32.AND P5, PT, R33.reuse, 0x3, PT
    0x05c0  ISETP.GE.U32.AND P2, PT, R33.reuse, 0x6, PT
    0x05d0  ISETP.NE.U32.AND P1, PT, R33.reuse, 0x7, PT
    0x05e0  ISETP.GE.U32.AND P4, PT, R33.reuse, 0x4, PT
    0x05f0  ISETP.GE.U32.AND P3, PT, R33.reuse, 0x5, PT
    0x0600  ISETP.NE.U32.AND P6, PT, R33, 0x1, PT
    0x0610  MOV R18, R34.reuse
    0x0620  MOV R19, R35.reuse
    0x0630  LDG.E.NA.64.CONSTANT R110, desc[UR12][R36.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0640  @P5 LEA R16, P0, R5.reuse, R34.reuse, 0x4
    0x0650  @P2 IMAD R3, R20.reuse, 0x28, RZ
    0x0660  @P5 LDG.E.NA.64.CONSTANT R98, desc[UR12][R36.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0670  @!P1 IMAD R2, R20, 0x30, RZ
    0x0680  @P5 LEA.HI.X R17, R5.reuse, R35, R20, 0x4, P0
    0x0690  @P2 IMAD.WIDE.U32 R10, R5.reuse, 0x28, R18.reuse
    0x06a0  @P3 LEA R12, P0, R5.reuse, R34, 0x5
    0x06b0  @P3 LDG.E.NA.64.CONSTANT R90, desc[UR12][R36.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x06c0  @!P1 IMAD.WIDE.U32 R8, R5, 0x30, R18
    0x06d0  @P4 LDG.E.NA.64.CONSTANT R94, desc[UR12][R36.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x06e0  @P4 IMAD R4, R20, 0x18, RZ
    0x06f0  @P4 IMAD.WIDE.U32 R14, R5, 0x18, R18
    0x0700  @P2 IADD3 R11, PT, PT, R11, R3, RZ
    0x0710  @!P1 IADD3 R9, PT, PT, R9, R2, RZ
    0x0720  @P3 LEA.HI.X R13, R5.reuse, R35, R20, 0x5, P0
    0x0730  @P6 IMAD.WIDE R6, R5, 0x8, R18
    0x0740  @P4 IADD3 R15, PT, PT, R15, R4, RZ
    0x0750  LDG.E.CONSTANT R34, desc[UR12][R18.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0760  IMAD.WIDE R2, R46, 0x8, R36
    0x0770  @P6 LDG.E.CONSTANT R32, desc[UR12][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x0780  @P5 LDG.E.CONSTANT R30, desc[UR12][R16.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x0790  @P3 LDG.E.CONSTANT R26, desc[UR12][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x07a0  @P4 LDG.E.CONSTANT R28, desc[UR12][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x07b0  @P2 LDG.E.CONSTANT R24, desc[UR12][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x07c0  @!P1 LDG.E.CONSTANT R22, desc[UR12][R8.64]   <- GLOBAL_READ_WEIGHT_MERGED (addr/guard <- DRV:0x358,P#1:T,P#2:T,P#7:I,P#8:I,SR)
    0x07d0  @P2 LDG.E.NA.64.CONSTANT R86, desc[UR12][R36.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07e0  @P6 LDG.E.NA.64.CONSTANT R106, desc[UR12][R36.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07f0  @!P1 LDG.E.NA.64.CONSTANT R82, desc[UR12][R36.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0800  @P5 LDG.E.NA.64.CONSTANT R96, desc[UR12][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0810  @P3 LDG.E.NA.64.CONSTANT R88, desc[UR12][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0820  @P4 LDG.E.NA.64.CONSTANT R92, desc[UR12][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0830  @P2 LDG.E.NA.64.CONSTANT R84, desc[UR12][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0840  @P6 LDG.E.NA.64.CONSTANT R104, desc[UR12][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0850  @!P1 LDG.E.NA.64.CONSTANT R80, desc[UR12][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0860  LDG.E.NA.64.CONSTANT R108, desc[UR12][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0870  LDCU UR6, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0x0880  UISETP.GT.U32.AND UP0, UPT, UR17, 0x4, UPT
    0x0890  UISETP.NE.U32.AND UP1, UPT, UR6, URZ, UPT
    0x08a0  BRA.U !UP1, 0x8e0   <- BRANCH (pred <- P#12:I)
    0x08b0  ISETP.NE.U32.AND P0, PT, R60, RZ, PT
    0x08c0  ACQBULK
    0x4df0  LDCU UR6, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0x4e00  ISETP.GE.AND P0, PT, R112, R25, PT
    0x4e10  UISETP.NE.U32.AND UP0, UPT, UR6, URZ, UPT
    0x4e20  BRA.U !UP0, 0x4e60   <- BRANCH (pred <- P#12:I)
    0x4e30  ISETP.NE.U32.AND P1, PT, R60, RZ, PT
    0x4e40  ACQBULK
    0xaa90  LDCU UR5, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0xaaa0  ISETP.NE.U32.AND P0, PT, RZ, UR5, PT
    0xaac0  ISETP.NE.U32.AND P0, PT, R60, RZ, PT
    0xaad0  ACQBULK

## dense_smallm_bf16x_m16_rt1_sm120.cubin :: kernel_cutlass__dense_smallm_bf16x_m16_rt1_kernel_tensorptri64gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641_0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4, #12:0x78/4
- allowed weight tensors: [1, 2]; pdl param p+0x78(#12); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_smallm_bf16x_m8_rt1_sm120.cubin :: kernel_cutlass__dense_smallm_bf16x_m8_rt1_kernel_tensorptri64gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641__1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4, #12:0x78/4
- allowed weight tensors: [1, 2]; pdl param p+0x78(#12); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (142, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  LDC R9, c[0x0][0x3e8]   <- PARAM_READ (P#8:I)
    0x0020  S2R R14, SR_TID.X
    0x0030  UMOV UR5, 0x400
    0x0040  LDCU.64 UR6, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x0050  S2UR UR13, SR_CgaCtaId
    0x0060  S2UR UR4, SR_CTAID.X
    0x0070  LDC R103, c[0x0][0x3e4]   <- PARAM_READ (P#7:I)
    0x0080  SHF.R.S32.HI R18, RZ, 0x5, R9
    0x0090  ISETP.GT.AND P0, PT, R18, 0xa0, PT
    0x00a0  LDC R12, c[0x0][0x370]   <- PARAM_READ (DRV:0x370)
    0x00b0  ULEA UR13, UR13, UR5, 0x18
    0x00c0  SHF.R.U32.HI R83, RZ, 0x5, R14
    0x00d0  LOP3.LUT R16, R14, 0x1f, RZ, 0xc0, !PT
    0x00e0  UIADD3 UR11, UPT, UPT, UR13, 0xa100, URZ
    0x00f0  MOV R125, UR4
    0x0100  SHF.R.S32.HI R124, RZ, 0x4, R103
    0x0110  @P0 BRA 0x7a90
    0x0120  IADD3 R2, PT, PT, -R83, R18, RZ
    0x0130  IADD3 R0, PT, PT, R2.reuse, 0x7, RZ
    0x0140  ISETP.GT.AND P0, PT, R2, RZ, PT
    0x0150  SHF.R.S32.HI R0, RZ, 0x3, R0
    0x0160  SEL R36, R0, RZ, P0
    0x0170  ISETP.GE.AND P0, PT, R36, 0x1, PT
    0x0180  ISETP.GE.OR P0, PT, R125, R124, !P0
    0x0190  @P0 BRA 0x800
    0x01a0  LDCU.64 UR8, c[0x0][0x390]   <- PARAM_READ (P#1:T)
    0x01b0  SHF.R.U32.HI R4, RZ, 0x2, R16
    0x01c0  IMAD.SHL.U32 R3, R14, 0x8, RZ
    0x01d0  SHF.R.U32.HI R0, RZ, 0x7, R14
    0x01e0  LDCU.64 UR4, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0x01f0  SHF.R.S32.HI R8, RZ, 0x1f, R103
    0x0200  IMAD R4, R125, 0x10, R4
    0x0210  LOP3.LUT R7, R3, 0x18, RZ, 0xc0, !PT
    0x0220  ISETP.GE.U32.AND P1, PT, R36, 0x8, PT
    0x0230  SHF.R.S32.HI R5, RZ, 0x1f, R9
    0x0240  LOP3.LUT R2, R4, 0x8, R3, 0xf8, !PT
    0x0250  MOV R3, RZ
    0x0260  LOP3.LUT R6, R7, 0xe0, R14, 0xf8, !PT
    0x0270  IMAD R34, R5, R4, RZ
    0x0280  MOV R7, RZ
    0x0290  IMAD.WIDE.U32 R2, R0, R103, R2
    0x02a0  IADD.64 R6, R6, UR8
    0x02b0  IMAD R0, R8, R0, RZ
    0x02c0  LEA R26, P0, R2, UR4, 0x2
    0x02d0  IMAD.WIDE.U32 R6, R4, R9, R6
    0x02e0  IADD3 R0, PT, PT, R3, R0, RZ
    0x02f0  IADD3 R35, PT, PT, R7, R34, RZ
    0x0300  LEA.HI.X R27, R2, UR5, R0, 0x2, P0
    0x0310  MOV R34, R6
    0x0320  @!P1 BRA 0x540
    0x0330  IMAD.WIDE R22, R103, 0x8, R26
    0x0340  LDG.E.CONSTANT R25, desc[UR6][R26.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0350  IMAD.WIDE R2, R9, 0x8, R34
    0x0360  LDG.E.NA.64.CONSTANT R80, desc[UR6][R34.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0370  IMAD.WIDE R20, R103.reuse, 0x8, R22
    0x0380  LDG.E.NA.64.CONSTANT R76, desc[UR6][R34.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0390  LDG.E.CONSTANT R23, desc[UR6][R22.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x03a0  IMAD.WIDE R32, R103, 0x8, R20
    0x03b0  LDG.E.CONSTANT R21, desc[UR6][R20.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x03c0  IMAD.WIDE R30, R103, 0x8, R32
    0x03d0  LDG.E.CONSTANT R19, desc[UR6][R32.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x03e0  LDG.E.CONSTANT R17, desc[UR6][R30.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x03f0  IMAD.WIDE R28, R103, 0x8, R30
    0x0400  LDG.E.NA.64.CONSTANT R72, desc[UR6][R34.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0410  IMAD.WIDE R4, R103, 0x8, R28
    0x0420  LDG.E.CONSTANT R15, desc[UR6][R28.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0430  LDG.E.CONSTANT R13, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0440  IMAD.WIDE R6, R103, 0x8, R4
    0x0450  LDG.E.NA.64.CONSTANT R68, desc[UR6][R34.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0460  LDG.E.CONSTANT R11, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0470  LDG.E.NA.64.CONSTANT R64, desc[UR6][R34.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0480  LDG.E.NA.64.CONSTANT R60, desc[UR6][R34.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0490  LDG.E.NA.64.CONSTANT R56, desc[UR6][R34.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04a0  LDG.E.NA.64.CONSTANT R52, desc[UR6][R34.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04b0  LDG.E.NA.64.CONSTANT R78, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04c0  LDG.E.NA.64.CONSTANT R74, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04d0  LDG.E.NA.64.CONSTANT R70, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04e0  LDG.E.NA.64.CONSTANT R66, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04f0  LDG.E.NA.64.CONSTANT R62, desc[UR6][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0500  LDG.E.NA.64.CONSTANT R58, desc[UR6][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0510  LDG.E.NA.64.CONSTANT R54, desc[UR6][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0520  LDG.E.NA.64.CONSTANT R50, desc[UR6][R2.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0530  BRA 0x800
    0x0540  ISETP.GE.U32.AND P5, PT, R36.reuse, 0x3, PT
    0x0550  ISETP.GE.U32.AND P4, PT, R36.reuse, 0x4, PT
    0x0560  ISETP.GE.U32.AND P2, PT, R36.reuse, 0x6, PT
    0x0570  ISETP.NE.U32.AND P1, PT, R36.reuse, 0x7, PT
    0x0580  ISETP.GE.U32.AND P3, PT, R36.reuse, 0x5, PT
    0x0590  ISETP.NE.U32.AND P6, PT, R36, 0x1, PT
    0x05a0  MOV R32, R26.reuse
    0x05b0  MOV R33, R27
    0x05c0  LDG.E.NA.64.CONSTANT R80, desc[UR6][R34.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x05d0  LDG.E.CONSTANT R25, desc[UR6][R32.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x05e0  @P5 LEA R30, P0, R103, R26, 0x4
    0x05f0  @P4 IMAD R3, R8, 0x18, RZ
    0x0600  @P2 IMAD R2, R8.reuse, 0x28, RZ
    0x0610  @P5 LEA.HI.X R31, R103.reuse, R27, R8, 0x4, P0
    0x0620  @P4 IMAD.WIDE.U32 R28, R103.reuse, 0x18, R32.reuse
    0x0630  @P3 LEA R26, P0, R103.reuse, R26, 0x5
    0x0640  @P5 LDG.E.NA.64.CONSTANT R72, desc[UR6][R34.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0650  @P2 IMAD.WIDE.U32 R10, R103, 0x28, R32
    0x0660  @P3 LDG.E.NA.64.CONSTANT R64, desc[UR6][R34.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0670  @!P1 IMAD R0, R8, 0x30, RZ
    0x0680  @!P1 IMAD.WIDE.U32 R6, R103, 0x30, R32
    0x0690  @P4 IADD3 R29, PT, PT, R29, R3, RZ
    0x06a0  @P2 IADD3 R11, PT, PT, R11, R2, RZ
    0x06b0  @P3 LEA.HI.X R27, R103.reuse, R27, R8, 0x5, P0
    0x06c0  @P6 IMAD.WIDE R4, R103, 0x8, R32
    0x06d0  @!P1 IADD3 R7, PT, PT, R7, R0, RZ
    0x06e0  @P5 LDG.E.CONSTANT R21, desc[UR6][R30.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x06f0  IMAD.WIDE R2, R9, 0x8, R34
    0x0700  @P6 LDG.E.CONSTANT R23, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x0710  @P3 LDG.E.CONSTANT R17, desc[UR6][R26.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x0720  @P4 LDG.E.CONSTANT R19, desc[UR6][R28.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x0730  @P2 LDG.E.CONSTANT R15, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x0740  @!P1 LDG.E.CONSTANT R13, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT_MERGED (addr/guard <- DRV:0x358,P#1:T,P#2:T,P#7:I,P#8:I,SR)
    0x0750  @P4 LDG.E.NA.64.CONSTANT R68, desc[UR6][R34.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0760  @P2 LDG.E.NA.64.CONSTANT R60, desc[UR6][R34.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0770  @P6 LDG.E.NA.64.CONSTANT R76, desc[UR6][R34.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0780  @!P1 LDG.E.NA.64.CONSTANT R56, desc[UR6][R34.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0790  @P5 LDG.E.NA.64.CONSTANT R70, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07a0  @P3 LDG.E.NA.64.CONSTANT R62, desc[UR6][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07b0  @P4 LDG.E.NA.64.CONSTANT R66, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07c0  @P2 LDG.E.NA.64.CONSTANT R58, desc[UR6][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07d0  @P6 LDG.E.NA.64.CONSTANT R74, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07e0  @!P1 LDG.E.NA.64.CONSTANT R54, desc[UR6][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07f0  LDG.E.NA.64.CONSTANT R78, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0800  LDCU UR4, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0x0810  LDC R27, c[0x0][0x3e0]   <- PARAM_READ (P#6:I)
    0x0820  ISETP.GT.AND P1, PT, R18, 0x40, PT
    0x0830  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0840  ISETP.GT.OR P1, PT, R27, 0x4, P1
    0x0850  BRA.U !UP0, 0x890   <- BRANCH (pred <- P#12:I)
    0x0860  ISETP.NE.U32.AND P0, PT, R14, RZ, PT
    0x0870  ACQBULK
    0x7a90  LDCU UR4, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0x7aa0  ISETP.GE.AND P0, PT, R125, R124, PT
    0x7ab0  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x7ac0  BRA.U !UP0, 0x7b00   <- BRANCH (pred <- P#12:I)
    0x7ad0  ISETP.NE.U32.AND P1, PT, R14, RZ, PT
    0x7ae0  ACQBULK

## dense_smallm_bf16x_m8_rt1_sm120.cubin :: kernel_cutlass__dense_smallm_bf16x_m8_rt1_kernel_tensorptri64gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641__0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4, #12:0x78/4
- allowed weight tensors: [1, 2]; pdl param p+0x78(#12); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_smallm_bf16x_m8_sm120.cubin :: kernel_cutlass__dense_smallm_bf16x_m8_kernel_tensorptri64gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641______1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4, #12:0x78/4
- allowed weight tensors: [1, 2]; pdl param p+0x78(#12); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (142, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  LDC R9, c[0x0][0x3e8]   <- PARAM_READ (P#8:I)
    0x0020  S2R R38, SR_TID.X
    0x0030  UMOV UR8, 0x400
    0x0040  LDCU.64 UR6, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x0050  S2UR UR5, SR_CgaCtaId
    0x0060  S2UR UR4, SR_CTAID.X
    0x0070  LDC R0, c[0x0][0x3e4]   <- PARAM_READ (P#7:I)
    0x0080  SHF.R.S32.HI R40, RZ, 0x5, R9
    0x0090  ISETP.GT.AND P0, PT, R40, 0x80, PT
    0x00a0  LDC R36, c[0x0][0x370]   <- PARAM_READ (DRV:0x370)
    0x00b0  ULEA UR5, UR5, UR8, 0x18
    0x00c0  SHF.R.U32.HI R167, RZ, 0x5, R38
    0x00d0  LOP3.LUT R164, R38, 0x1f, RZ, 0xc0, !PT
    0x00e0  UIADD3 UR13, UPT, UPT, UR5, 0x8100, URZ
    0x00f0  MOV R165, UR4
    0x0100  SHF.R.S32.HI R52, RZ, 0x5, R0
    0x0110  @P0 BRA 0x7500
    0x0120  IADD3 R3, PT, PT, -R167, R40, RZ
    0x0130  ISETP.GE.AND P1, PT, R165, R52, PT
    0x0140  IADD3 R2, PT, PT, R3.reuse, 0x7, RZ
    0x0150  ISETP.GT.AND P0, PT, R3, RZ, PT
    0x0160  SHF.R.S32.HI R2, RZ, 0x3, R2
    0x0170  SEL R161, R2, RZ, P0
    0x0180  ISETP.GE.AND P0, PT, R161, 0x1, PT
    0x0190  ISETP.GE.OR P0, PT, R165, R52, !P0
    0x01a0  @P0 BRA 0x800
    0x01b0  LDCU.64 UR10, c[0x0][0x390]   <- PARAM_READ (P#1:T)
    0x01c0  IMAD.SHL.U32 R5, R38, 0x8, RZ
    0x01d0  SHF.R.U32.HI R2, RZ, 0x2, R164
    0x01e0  LDCU.64 UR8, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0x01f0  SHF.R.U32.HI R7, RZ, 0x7, R38
    0x0200  LOP3.LUT R13, R5, 0x18, RZ, 0xc0, !PT
    0x0210  IMAD R2, R165, 0x20, R2
    0x0220  SHF.R.S32.HI R3, RZ, 0x1f, R0
    0x0230  LOP3.LUT R12, R13, 0xe0, R38, 0xf8, !PT
    0x0240  LOP3.LUT R4, R2, 0x8, R5, 0xf8, !PT
    0x0250  MOV R13, RZ
    0x0260  MOV R5, RZ
    0x0270  ISETP.GE.U32.AND P2, PT, R161, 0x4, PT
    0x0280  SHF.R.S32.HI R11, RZ, 0x1f, R9
    0x0290  IADD.64 R12, R12, UR10
    0x02a0  IMAD.WIDE.U32 R4, R7, R0, R4
    0x02b0  IMAD R7, R3, R7, RZ
    0x02c0  LEA R16, P0, R4, UR8, 0x2
    0x02d0  IMAD R14, R11, R2, RZ
    0x02e0  IMAD.WIDE.U32 R12, R2, R9, R12
    0x02f0  IADD3 R2, PT, PT, R5, R7, RZ
    0x0300  IADD3 R15, PT, PT, R13, R14, RZ
    0x0310  LEA.HI.X R17, R4, UR9, R2, 0x2, P0
    0x0320  MOV R14, R12
    0x0330  @!P2 BRA 0x530
    0x0340  IMAD.WIDE R12, R0.reuse, 0x8, R16
    0x0350  LDG.E.CONSTANT R31, desc[UR6][R16.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0360  IMAD.WIDE R6, R9.reuse, 0x8, R14
    0x0370  LDG.E.CONSTANT R29, desc[UR6][R16.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0380  IMAD.WIDE R2, R0.reuse, 0x8, R12
    0x0390  LDG.E.CONSTANT R37, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x03a0  IMAD.WIDE R4, R9.reuse, 0x8, R6
    0x03b0  LDG.E.CONSTANT R35, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x03c0  IMAD.WIDE R10, R0, 0x8, R2
    0x03d0  LDG.E.CONSTANT R25, desc[UR6][R2.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x03e0  LDG.E.CONSTANT R27, desc[UR6][R12.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x03f0  LDG.E.CONSTANT R33, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0400  LDG.E.CONSTANT R23, desc[UR6][R10.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0410  LDG.E.NA.64.CONSTANT R108, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0420  LDG.E.NA.64.CONSTANT R120, desc[UR6][R14.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0430  LDG.E.NA.64.CONSTANT R116, desc[UR6][R14.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0440  IMAD.WIDE R2, R9, 0x8, R4
    0x0450  LDG.E.NA.64.CONSTANT R112, desc[UR6][R14.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0460  LDG.E.NA.64.CONSTANT R106, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0470  LDG.E.NA.64.CONSTANT R118, desc[UR6][R6.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0480  LDG.E.NA.64.CONSTANT R114, desc[UR6][R6.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0490  LDG.E.NA.64.CONSTANT R110, desc[UR6][R6.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04a0  LDG.E.NA.64.CONSTANT R100, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04b0  LDG.E.NA.64.CONSTANT R104, desc[UR6][R4.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04c0  LDG.E.NA.64.CONSTANT R96, desc[UR6][R4.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04d0  LDG.E.NA.64.CONSTANT R92, desc[UR6][R4.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04e0  LDG.E.NA.64.CONSTANT R98, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04f0  LDG.E.NA.64.CONSTANT R102, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0500  LDG.E.NA.64.CONSTANT R94, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0510  LDG.E.NA.64.CONSTANT R70, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0520  BRA 0x800
    0x0530  ISETP.NE.U32.AND P0, PT, R161, 0x2, PT
    0x0540  @P0 BRA 0x660
    0x0550  IMAD.WIDE R6, R9.reuse, 0x8, R14
    0x0560  LDG.E.CONSTANT R31, desc[UR6][R16.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0570  IMAD.WIDE R10, R0, 0x8, R16
    0x0580  LDG.E.CONSTANT R29, desc[UR6][R16.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0590  IMAD.WIDE R4, R9.reuse, 0x8, R6
    0x05a0  LDG.E.CONSTANT R37, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x05b0  LDG.E.CONSTANT R27, desc[UR6][R10.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x05c0  IMAD.WIDE R2, R9, 0x8, R4
    0x05d0  LDG.E.NA.64.CONSTANT R108, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x05e0  LDG.E.NA.64.CONSTANT R120, desc[UR6][R14.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x05f0  LDG.E.NA.64.CONSTANT R106, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0600  LDG.E.NA.64.CONSTANT R118, desc[UR6][R6.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0610  LDG.E.NA.64.CONSTANT R100, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0620  LDG.E.NA.64.CONSTANT R104, desc[UR6][R4.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0630  LDG.E.NA.64.CONSTANT R98, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0640  LDG.E.NA.64.CONSTANT R102, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0650  BRA 0x800
    0x0660  ISETP.NE.U32.AND P2, PT, R161.reuse, 0x3, PT
    0x0670  ISETP.NE.U32.AND P3, PT, R161, 0x1, PT
    0x0680  IMAD.WIDE R6, R9.reuse, 0x8, R14
    0x0690  LDG.E.CONSTANT R31, desc[UR6][R16.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x06a0  LDG.E.CONSTANT R29, desc[UR6][R16.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x06b0  IMAD.WIDE R4, R9, 0x8, R6
    0x06c0  LDG.E.NA.64.CONSTANT R108, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x06d0  @!P2 LEA R12, P0, R0.reuse, R16, 0x4
    0x06e0  @P3 IMAD.WIDE R10, R0.reuse, 0x8, R16
    0x06f0  @P3 LDG.E.NA.64.CONSTANT R120, desc[UR6][R14.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0700  @!P2 LEA.HI.X R13, R0, R17, R3, 0x4, P0
    0x0710  IMAD.WIDE R2, R9, 0x8, R4
    0x0720  @P3 LDG.E.CONSTANT R37, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x0730  @P3 LDG.E.CONSTANT R27, desc[UR6][R10.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x0740  @!P2 LDG.E.CONSTANT R35, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT_MERGED (addr/guard <- DRV:0x358,P#1:T,P#2:T,P#7:I,P#8:I,SR)
    0x0750  @!P2 LDG.E.CONSTANT R25, desc[UR6][R12.64+0x40]   <- GLOBAL_READ_WEIGHT_MERGED (addr/guard <- DRV:0x358,P#1:T,P#2:T,P#7:I,P#8:I,SR)
    0x0760  @!P2 LDG.E.NA.64.CONSTANT R116, desc[UR6][R14.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0770  @P3 LDG.E.NA.64.CONSTANT R118, desc[UR6][R6.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0780  @!P2 LDG.E.NA.64.CONSTANT R114, desc[UR6][R6.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0790  LDG.E.NA.64.CONSTANT R106, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07a0  @P3 LDG.E.NA.64.CONSTANT R104, desc[UR6][R4.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07b0  @!P2 LDG.E.NA.64.CONSTANT R96, desc[UR6][R4.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07c0  LDG.E.NA.64.CONSTANT R100, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07d0  @P3 LDG.E.NA.64.CONSTANT R102, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07e0  @!P2 LDG.E.NA.64.CONSTANT R94, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07f0  LDG.E.NA.64.CONSTANT R98, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0800  LDCU UR4, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0x0810  LDC R39, c[0x0][0x3e0]   <- PARAM_READ (P#6:I)
    0x0820  ISETP.GT.AND P2, PT, R40, 0x40, PT
    0x0830  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0840  ISETP.GT.OR P2, PT, R39, 0x4, P2
    0x0850  BRA.U !UP0, 0x890   <- BRANCH (pred <- P#12:I)
    0x0860  ISETP.NE.U32.AND P0, PT, R38, RZ, PT
    0x0870  ACQBULK
    0x7500  LDCU UR4, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0x7510  ISETP.GE.AND P0, PT, R165, R52, PT
    0x7520  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x7530  BRA.U !UP0, 0x7570   <- BRANCH (pred <- P#12:I)
    0x7540  ISETP.NE.U32.AND P1, PT, R38, RZ, PT
    0x7550  ACQBULK

## dense_smallm_bf16x_m8_sm120.cubin :: kernel_cutlass__dense_smallm_bf16x_m8_kernel_tensorptri64gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641______0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4, #12:0x78/4
- allowed weight tensors: [1, 2]; pdl param p+0x78(#12); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_smallm_bf16x_sm120.cubin :: kernel_cutlass__dense_smallm_bf16x_kernel_tensorptri64gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641________1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4, #12:0x78/4
- allowed weight tensors: [1, 2]; pdl param p+0x78(#12); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (285, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2UR UR10, SR_CTAID.Y
    0x0020  S2R R99, SR_TID.X
    0x0030  UMOV UR4, 0x400
    0x0040  LDC R22, c[0x0][0x3e0]   <- PARAM_READ (P#6:I)
    0x0050  S2UR UR11, SR_CgaCtaId
    0x0060  USHF.L.U32 UR10, UR10, 0x5, URZ
    0x0070  LDC R140, c[0x0][0x370]   <- PARAM_READ (DRV:0x370)
    0x0080  IADD3 R22, PT, PT, R22, -UR10, RZ
    0x0090  ISETP.GE.AND P0, PT, R22, 0x1, PT
    0x00a0  ULEA UR11, UR11, UR4, 0x18
    0x00b0  @!P0 BRA 0x1c3a0
    0x00c0  LDC R127, c[0x0][0x3e8]   <- PARAM_READ (P#8:I)
    0x00d0  S2R R141, SR_CTAID.X
    0x00e0  ISETP.GT.U32.AND P0, PT, R22.reuse, 0x10, PT
    0x00f0  LDCU.64 UR6, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x0100  VIMNMX.S32 R139, R22, 0x20, PT
    0x0110  SHF.R.U32.HI R137, RZ, 0x5, R99
    0x0120  LOP3.LUT R16, R99, 0x1f, RZ, 0xc0, !PT
    0x0130  LDC R183, c[0x0][0x3e4]   <- PARAM_READ (P#7:I)
    0x0140  SHF.R.S32.HI R18, RZ, 0x5, R127
    0x0150  SHF.R.S32.HI R20, RZ, 0x4, R183
    0x0160  @P0 BRA 0xd100
    0x0170  ISETP.GT.AND P0, PT, R18, 0x80, PT
    0x0180  UIADD3 UR8, UPT, UPT, UR11, 0x10200, URZ
    0x0190  @P0 BRA 0x7a60
    0x01a0  IADD3 R2, PT, PT, -R137, R18, RZ
    0x01b0  IADD3 R0, PT, PT, R2.reuse, 0x7, RZ
    0x01c0  ISETP.GT.AND P0, PT, R2, RZ, PT
    0x01d0  SHF.R.S32.HI R0, RZ, 0x3, R0
    0x01e0  SEL R158, R0, RZ, P0
    0x01f0  ISETP.GE.AND P0, PT, R158, 0x1, PT
    0x0200  ISETP.GE.OR P0, PT, R141, R20, !P0
    0x0210  @P0 BRA 0x880
    0x0220  LDCU.64 UR12, c[0x0][0x390]   <- PARAM_READ (P#1:T)
    0x0230  SHF.R.U32.HI R4, RZ, 0x2, R16
    0x0240  IMAD.SHL.U32 R3, R99, 0x8, RZ
    0x0250  SHF.R.U32.HI R0, RZ, 0x7, R99
    0x0260  LDCU.64 UR4, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0x0270  SHF.R.S32.HI R24, RZ, 0x1f, R183
    0x0280  IMAD R4, R141, 0x10, R4
    0x0290  LOP3.LUT R6, R3, 0x18, RZ, 0xc0, !PT
    0x02a0  MOV R7, RZ
    0x02b0  ISETP.GE.U32.AND P1, PT, R158, 0x8, PT
    0x02c0  LOP3.LUT R2, R4, 0x8, R3, 0xf8, !PT
    0x02d0  MOV R3, RZ
    0x02e0  LOP3.LUT R6, R6, 0xe0, R99, 0xf8, !PT
    0x02f0  SHF.R.S32.HI R5, RZ, 0x1f, R127
    0x0300  IMAD.WIDE.U32 R2, R0, R183, R2
    0x0310  IADD.64 R6, R6, UR12
    0x0320  IMAD R0, R24, R0, RZ
    0x0330  LEA R10, P0, R2, UR4, 0x2
    0x0340  IMAD R34, R5, R4, RZ
    0x0350  IMAD.WIDE.U32 R6, R4, R127, R6
    0x0360  IADD3 R0, PT, PT, R3, R0, RZ
    0x0370  IADD3 R35, PT, PT, R7, R34, RZ
    0x0380  LEA.HI.X R11, R2, UR5, R0, 0x2, P0
    0x0390  MOV R34, R6
    0x03a0  @!P1 BRA 0x5c0
    0x03b0  IMAD.WIDE R28, R183, 0x8, R10
    0x03c0  LDG.E.CONSTANT R31, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x03d0  IMAD.WIDE R2, R127, 0x8, R34
    0x03e0  LDG.E.NA.64.CONSTANT R96, desc[UR6][R34.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x03f0  IMAD.WIDE R26, R183.reuse, 0x8, R28
    0x0400  LDG.E.NA.64.CONSTANT R92, desc[UR6][R34.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0410  LDG.E.CONSTANT R29, desc[UR6][R28.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0420  IMAD.WIDE R14, R183, 0x8, R26
    0x0430  LDG.E.CONSTANT R27, desc[UR6][R26.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0440  IMAD.WIDE R12, R183, 0x8, R14
    0x0450  LDG.E.CONSTANT R25, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0460  LDG.E.CONSTANT R23, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0470  IMAD.WIDE R8, R183, 0x8, R12
    0x0480  LDG.E.NA.64.CONSTANT R88, desc[UR6][R34.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0490  IMAD.WIDE R4, R183, 0x8, R8
    0x04a0  LDG.E.CONSTANT R21, desc[UR6][R8.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x04b0  LDG.E.CONSTANT R19, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x04c0  IMAD.WIDE R6, R183, 0x8, R4
    0x04d0  LDG.E.NA.64.CONSTANT R84, desc[UR6][R34.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x04e0  LDG.E.CONSTANT R17, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x04f0  LDG.E.NA.64.CONSTANT R80, desc[UR6][R34.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0500  LDG.E.NA.64.CONSTANT R76, desc[UR6][R34.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0510  LDG.E.NA.64.CONSTANT R72, desc[UR6][R34.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0520  LDG.E.NA.64.CONSTANT R68, desc[UR6][R34.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0530  LDG.E.NA.64.CONSTANT R94, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0540  LDG.E.NA.64.CONSTANT R90, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0550  LDG.E.NA.64.CONSTANT R86, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0560  LDG.E.NA.64.CONSTANT R82, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0570  LDG.E.NA.64.CONSTANT R78, desc[UR6][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0580  LDG.E.NA.64.CONSTANT R74, desc[UR6][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0590  LDG.E.NA.64.CONSTANT R70, desc[UR6][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x05a0  LDG.E.NA.64.CONSTANT R66, desc[UR6][R2.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x05b0  BRA 0x880
    0x05c0  ISETP.GE.U32.AND P5, PT, R158.reuse, 0x3, PT
    0x05d0  ISETP.GE.U32.AND P4, PT, R158.reuse, 0x4, PT
    0x05e0  ISETP.GE.U32.AND P2, PT, R158.reuse, 0x6, PT
    0x05f0  ISETP.NE.U32.AND P1, PT, R158.reuse, 0x7, PT
    0x0600  ISETP.GE.U32.AND P3, PT, R158.reuse, 0x5, PT
    0x0610  ISETP.NE.U32.AND P6, PT, R158, 0x1, PT
    0x0620  MOV R32, R10.reuse
    0x0630  MOV R33, R11
    0x0640  LDG.E.NA.64.CONSTANT R96, desc[UR6][R34.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0650  LDG.E.CONSTANT R31, desc[UR6][R32.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0x0660  @P5 LEA R14, P0, R183, R10, 0x4
    0x0670  @P4 IMAD R3, R24, 0x18, RZ
    0x0680  @P2 IMAD R2, R24.reuse, 0x28, RZ
    0x0690  @P5 LEA.HI.X R15, R183.reuse, R11, R24, 0x4, P0
    0x06a0  @P4 IMAD.WIDE.U32 R12, R183.reuse, 0x18, R32.reuse
    0x06b0  @P3 LEA R10, P0, R183.reuse, R10, 0x5
    0x06c0  @P5 LDG.E.NA.64.CONSTANT R88, desc[UR6][R34.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x06d0  @P2 IMAD.WIDE.U32 R8, R183, 0x28, R32
    0x06e0  @P3 LDG.E.NA.64.CONSTANT R80, desc[UR6][R34.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x06f0  @!P1 IMAD R0, R24, 0x30, RZ
    0x0700  @!P1 IMAD.WIDE.U32 R6, R183, 0x30, R32
    0x0710  @P4 IADD3 R13, PT, PT, R13, R3, RZ
    0x0720  @P2 IADD3 R9, PT, PT, R9, R2, RZ
    0x0730  @P3 LEA.HI.X R11, R183.reuse, R11, R24, 0x5, P0
    0x0740  @P6 IMAD.WIDE R4, R183, 0x8, R32
    0x0750  @!P1 IADD3 R7, PT, PT, R7, R0, RZ
    0x0760  @P5 LDG.E.CONSTANT R27, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x0770  IMAD.WIDE R2, R127, 0x8, R34
    0x0780  @P6 LDG.E.CONSTANT R29, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x0790  @P3 LDG.E.CONSTANT R23, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x07a0  @P4 LDG.E.CONSTANT R25, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x07b0  @P2 LDG.E.CONSTANT R21, desc[UR6][R8.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0x07c0  @!P1 LDG.E.CONSTANT R19, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT_MERGED (addr/guard <- DRV:0x358,P#1:T,P#2:T,P#7:I,P#8:I,SR)
    0x07d0  @P4 LDG.E.NA.64.CONSTANT R84, desc[UR6][R34.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07e0  @P2 LDG.E.NA.64.CONSTANT R76, desc[UR6][R34.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x07f0  @P6 LDG.E.NA.64.CONSTANT R92, desc[UR6][R34.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0800  @!P1 LDG.E.NA.64.CONSTANT R72, desc[UR6][R34.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0810  @P5 LDG.E.NA.64.CONSTANT R86, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0820  @P3 LDG.E.NA.64.CONSTANT R78, desc[UR6][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0830  @P4 LDG.E.NA.64.CONSTANT R82, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0840  @P2 LDG.E.NA.64.CONSTANT R74, desc[UR6][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0850  @P6 LDG.E.NA.64.CONSTANT R90, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0860  @!P1 LDG.E.NA.64.CONSTANT R70, desc[UR6][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0870  LDG.E.NA.64.CONSTANT R94, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0x0880  LDCU UR4, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0x0890  ISETP.GT.AND P1, PT, R18, 0x40, PT
    0x08a0  ISETP.GT.U32.OR P1, PT, R22, 0x4, P1
    0x08b0  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x08c0  BRA.U !UP0, 0x900   <- BRANCH (pred <- P#12:I)
    0x08d0  ISETP.NE.U32.AND P0, PT, R99, RZ, PT
    0x08e0  ACQBULK
    0x7a60  LDCU UR4, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0x7a70  ISETP.GE.AND P0, PT, R141, R20, PT
    0x7a80  SHF.L.U32 R0, R99, 0x1, RZ
    0x7a90  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x7aa0  BRA.U !UP0, 0x7ae0   <- BRANCH (pred <- P#12:I)
    0x7ab0  ISETP.NE.U32.AND P1, PT, R99, RZ, PT
    0x7ac0  ACQBULK
    0xd100  ISETP.GT.AND P0, PT, R18, 0x40, PT
    0xd110  UIADD3 UR15, UPT, UPT, UR11, 0x10400, URZ
    0xd120  UIADD3 UR4, UPT, UPT, UR11, 0x10c00, URZ
    0xd130  @P0 BRA 0x14690
    0xd140  IADD3 R2, PT, PT, -R137, R18, RZ
    0xd150  IADD3 R0, PT, PT, R2.reuse, 0x7, RZ
    0xd160  ISETP.GT.AND P0, PT, R2, RZ, PT
    0xd170  SHF.R.S32.HI R0, RZ, 0x3, R0
    0xd180  SEL R21, R0, RZ, P0
    0xd190  ISETP.GE.AND P0, PT, R21, 0x1, PT
    0xd1a0  ISETP.GE.OR P0, PT, R141, R20, !P0
    0xd1b0  @P0 BRA 0xd820
    0xd1c0  LDCU.64 UR12, c[0x0][0x390]   <- PARAM_READ (P#1:T)
    0xd1d0  SHF.R.U32.HI R4, RZ, 0x2, R16
    0xd1e0  IMAD.SHL.U32 R3, R99, 0x8, RZ
    0xd1f0  SHF.R.U32.HI R0, RZ, 0x7, R99
    0xd200  LDCU.64 UR8, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0xd210  SHF.R.S32.HI R24, RZ, 0x1f, R183
    0xd220  IMAD R4, R141, 0x10, R4
    0xd230  LOP3.LUT R6, R3, 0x18, RZ, 0xc0, !PT
    0xd240  MOV R7, RZ
    0xd250  ISETP.GE.U32.AND P0, PT, R21, 0x8, PT
    0xd260  LOP3.LUT R2, R4, 0x8, R3, 0xf8, !PT
    0xd270  MOV R3, RZ
    0xd280  LOP3.LUT R6, R6, 0xe0, R99, 0xf8, !PT
    0xd290  SHF.R.S32.HI R5, RZ, 0x1f, R127
    0xd2a0  IMAD.WIDE.U32 R2, R0, R183, R2
    0xd2b0  IADD.64 R6, R6, UR12
    0xd2c0  IMAD R0, R24, R0, RZ
    0xd2d0  LEA R10, P1, R2, UR8, 0x2
    0xd2e0  IMAD R56, R5, R4, RZ
    0xd2f0  IMAD.WIDE.U32 R6, R4, R127, R6
    0xd300  IADD3 R0, PT, PT, R3, R0, RZ
    0xd310  IADD3 R57, PT, PT, R7, R56, RZ
    0xd320  LEA.HI.X R11, R2, UR9, R0, 0x2, P1
    0xd330  MOV R56, R6
    0xd340  @!P0 BRA 0xd560
    0xd350  IMAD.WIDE R24, R183, 0x8, R10
    0xd360  LDG.E.CONSTANT R126, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0xd370  IMAD.WIDE R2, R127, 0x8, R56
    0xd380  LDG.E.CONSTANT R125, desc[UR6][R24.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0xd390  IMAD.WIDE R22, R183.reuse, 0x8, R24
    0xd3a0  LDG.E.NA.64.CONSTANT R52, desc[UR6][R56.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd3b0  LDG.E.CONSTANT R124, desc[UR6][R22.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0xd3c0  IMAD.WIDE R14, R183, 0x8, R22
    0xd3d0  LDG.E.NA.64.CONSTANT R48, desc[UR6][R56.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd3e0  IMAD.WIDE R12, R183, 0x8, R14
    0xd3f0  LDG.E.CONSTANT R98, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0xd400  LDG.E.CONSTANT R97, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0xd410  IMAD.WIDE R8, R183, 0x8, R12
    0xd420  LDG.E.NA.64.CONSTANT R44, desc[UR6][R56.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd430  IMAD.WIDE R4, R183, 0x8, R8
    0xd440  LDG.E.CONSTANT R96, desc[UR6][R8.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0xd450  LDG.E.CONSTANT R55, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0xd460  IMAD.WIDE R6, R183, 0x8, R4
    0xd470  LDG.E.NA.64.CONSTANT R40, desc[UR6][R56.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd480  LDG.E.CONSTANT R54, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0xd490  LDG.E.NA.64.CONSTANT R36, desc[UR6][R56.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd4a0  LDG.E.NA.64.CONSTANT R32, desc[UR6][R56.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd4b0  LDG.E.NA.64.CONSTANT R28, desc[UR6][R56.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd4c0  LDG.E.NA.64.CONSTANT R24, desc[UR6][R56.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd4d0  LDG.E.NA.64.CONSTANT R50, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd4e0  LDG.E.NA.64.CONSTANT R46, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd4f0  LDG.E.NA.64.CONSTANT R42, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd500  LDG.E.NA.64.CONSTANT R38, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd510  LDG.E.NA.64.CONSTANT R34, desc[UR6][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd520  LDG.E.NA.64.CONSTANT R30, desc[UR6][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd530  LDG.E.NA.64.CONSTANT R26, desc[UR6][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd540  LDG.E.NA.64.CONSTANT R22, desc[UR6][R2.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd550  BRA 0xd820
    0xd560  ISETP.GE.U32.AND P4, PT, R21.reuse, 0x3, PT
    0xd570  ISETP.GE.U32.AND P3, PT, R21.reuse, 0x4, PT
    0xd580  ISETP.GE.U32.AND P1, PT, R21.reuse, 0x6, PT
    0xd590  ISETP.NE.U32.AND P0, PT, R21.reuse, 0x7, PT
    0xd5a0  ISETP.GE.U32.AND P2, PT, R21.reuse, 0x5, PT
    0xd5b0  ISETP.NE.U32.AND P5, PT, R21, 0x1, PT
    0xd5c0  MOV R22, R10.reuse
    0xd5d0  MOV R23, R11
    0xd5e0  LDG.E.NA.64.CONSTANT R52, desc[UR6][R56.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd5f0  LDG.E.CONSTANT R126, desc[UR6][R22.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,SR)
    0xd600  @P4 LEA R14, P6, R183, R10, 0x4
    0xd610  @P3 IMAD R3, R24, 0x18, RZ
    0xd620  @P1 IMAD R2, R24.reuse, 0x28, RZ
    0xd630  @P4 LEA.HI.X R15, R183.reuse, R11, R24, 0x4, P6
    0xd640  @P3 IMAD.WIDE.U32 R12, R183.reuse, 0x18, R22.reuse
    0xd650  @P2 LEA R10, P6, R183.reuse, R10, 0x5
    0xd660  @P4 LDG.E.NA.64.CONSTANT R44, desc[UR6][R56.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd670  @P1 IMAD.WIDE.U32 R8, R183, 0x28, R22
    0xd680  @P2 LDG.E.NA.64.CONSTANT R36, desc[UR6][R56.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd690  @!P0 IMAD R0, R24, 0x30, RZ
    0xd6a0  @!P0 IMAD.WIDE.U32 R6, R183, 0x30, R22
    0xd6b0  @P3 IADD3 R13, PT, PT, R3, R13, RZ
    0xd6c0  @P1 IADD3 R9, PT, PT, R2, R9, RZ
    0xd6d0  @P2 LEA.HI.X R11, R183.reuse, R11, R24, 0x5, P6
    0xd6e0  @P5 IMAD.WIDE R4, R183, 0x8, R22
    0xd6f0  @!P0 IADD3 R7, PT, PT, R0, R7, RZ
    0xd700  @P4 LDG.E.CONSTANT R124, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0xd710  IMAD.WIDE R2, R127, 0x8, R56
    0xd720  @P5 LDG.E.CONSTANT R125, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0xd730  @P2 LDG.E.CONSTANT R97, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0xd740  @P3 LDG.E.CONSTANT R98, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0xd750  @P1 LDG.E.CONSTANT R96, desc[UR6][R8.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#7:I,P#8:I,SR)
    0xd760  @!P0 LDG.E.CONSTANT R55, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT_MERGED (addr/guard <- DRV:0x358,P#1:T,P#2:T,P#7:I,P#8:I,SR)
    0xd770  @P3 LDG.E.NA.64.CONSTANT R40, desc[UR6][R56.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd780  @P1 LDG.E.NA.64.CONSTANT R32, desc[UR6][R56.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd790  @P5 LDG.E.NA.64.CONSTANT R48, desc[UR6][R56.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd7a0  @!P0 LDG.E.NA.64.CONSTANT R28, desc[UR6][R56.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd7b0  @P4 LDG.E.NA.64.CONSTANT R42, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd7c0  @P2 LDG.E.NA.64.CONSTANT R34, desc[UR6][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd7d0  @P3 LDG.E.NA.64.CONSTANT R38, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd7e0  @P1 LDG.E.NA.64.CONSTANT R30, desc[UR6][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd7f0  @P5 LDG.E.NA.64.CONSTANT R46, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd800  @!P0 LDG.E.NA.64.CONSTANT R26, desc[UR6][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd810  LDG.E.NA.64.CONSTANT R50, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#1:T,P#8:I,SR)
    0xd820  LDCU UR5, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0xd830  ISETP.NE.U32.AND P0, PT, R18, 0x10, PT
    0xd840  IMAD R0, R139, R18, RZ
    0xd850  ISETP.NE.U32.AND P1, PT, R18, 0x40, P0
    0xd860  ISETP.NE.U32.AND P1, PT, R18, 0x20, P1
    0xd870  ISETP.NE.U32.AND P1, PT, R18, 0x8, P1
    0xd880  UISETP.NE.U32.AND UP0, UPT, UR5, URZ, UPT
    0xd890  ISETP.LT.OR P2, PT, R0, 0x100, P1
    0xd8a0  BRA.U !UP0, 0xd8e0   <- BRANCH (pred <- P#12:I)
    0xd8b0  ISETP.NE.U32.AND P1, PT, R99, RZ, PT
    0xd8c0  ACQBULK
    0x14690  LDCU UR5, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0x146a0  ISETP.GE.AND P0, PT, R141, R20, PT
    0x146b0  UISETP.NE.U32.AND UP0, UPT, UR5, URZ, UPT
    0x146c0  BRA.U !UP0, 0x14700   <- BRANCH (pred <- P#12:I)
    0x146d0  ISETP.NE.U32.AND P1, PT, R99, RZ, PT
    0x146e0  ACQBULK
    0x1c3a0  LDCU UR4, c[0x0][0x3f8]   <- PARAM_READ (P#12:I)
    0x1c3b0  ISETP.NE.U32.AND P0, PT, RZ, UR4, PT
    0x1c3d0  ISETP.NE.U32.AND P0, PT, R99, RZ, PT
    0x1c3e0  ACQBULK

## dense_smallm_bf16x_sm120.cubin :: kernel_cutlass__dense_smallm_bf16x_kernel_tensorptri64gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi641________0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4, #12:0x78/4
- allowed weight tensors: [1, 2]; pdl param p+0x78(#12); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_smallm_prequant_m16_rt1_sm120.cubin :: kernel_cutlass__dense_smallm_prequant_m16_rt1_kernel_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16_1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/16, #7:0x70/4, #8:0x74/4, #9:0x78/4, #10:0x7c/4, #11:0x80/4, #12:0x84/4, #13:0x88/4, #14:0x8c/4
- allowed weight tensors: [2, 3]; pdl param p+0x8c(#14); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (151, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R50, SR_CTAID.Y
    0x0020  LDC R51, c[0x0][0x3f0]   <- PARAM_READ (P#7:I)
    0x0030  UMOV UR5, 0x400
    0x0040  LDCU UR10, c[0x0][0x370]   <- PARAM_READ (DRV:0x370)
    0x0050  S2R R49, SR_TID.X
    0x0060  S2UR UR4, SR_CgaCtaId
    0x0070  IMAD R51, R50, -0x10, R51
    0x0080  ULEA UR4, UR4, UR5, 0x18
    0x0090  ISETP.GE.AND P0, PT, R51, 0x1, PT
    0x00a0  @!P0 BRA 0x66f0
    0x00b0  LDCU UR6, c[0x0][0x3f8]   <- PARAM_READ (P#9:I)
    0x00c0  S2UR UR5, SR_CTAID.X
    0x00d0  VIMNMX.S32 R51, R51, 0x10, PT
    0x00e0  SHF.R.U32.HI R0, RZ, 0x5, R49
    0x00f0  LDCU.64 UR16, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x0100  LOP3.LUT R48, R49, 0x1f, RZ, 0xc0, !PT
    0x0110  UIADD3 UR14, UPT, UPT, UR4, 0x8200, URZ
    0x0120  LDC R61, c[0x0][0x3f4]   <- PARAM_READ (P#8:I)
    0x0130  MOV R110, UR6
    0x0140  SHF.R.S32.HI R53, RZ, 0x5, R110
    0x0150  MOV R108, UR5
    0x0160  ISETP.GT.AND P0, PT, R53, 0x40, PT
    0x0170  SHF.R.S32.HI R25, RZ, 0x4, R61
    0x0180  @P0 BRA 0x3d80
    0x0190  IADD3 R3, PT, PT, -R0, R53, RZ
    0x01a0  IADD3 R2, PT, PT, R3.reuse, 0x7, RZ
    0x01b0  ISETP.GT.AND P0, PT, R3, RZ, PT
    0x01c0  SHF.R.S32.HI R2, RZ, 0x3, R2
    0x01d0  SEL R31, R2, RZ, P0
    0x01e0  ISETP.GE.AND P0, PT, R31, 0x1, PT
    0x01f0  ISETP.GE.OR P0, PT, R108, R25, !P0
    0x0200  @P0 BRA 0x870
    0x0210  LDCU.64 UR8, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0x0220  SHF.R.U32.HI R3, RZ, 0x2, R48
    0x0230  IMAD.SHL.U32 R4, R49, 0x8, RZ
    0x0240  SHF.R.U32.HI R2, RZ, 0x7, R49
    0x0250  LDCU.64 UR6, c[0x0][0x3b0]   <- PARAM_READ (P#3:T)
    0x0260  MOV R5, RZ
    0x0270  IMAD R3, R108, 0x10, R3
    0x0280  LOP3.LUT R6, R4, 0x18, RZ, 0xc0, !PT
    0x0290  SHF.R.S32.HI R20, RZ, 0x1f, R61
    0x02a0  LOP3.LUT R4, R3, 0x8, R4, 0xf8, !PT
    0x02b0  LOP3.LUT R6, R6, 0xe0, R49, 0xf8, !PT
    0x02c0  MOV R7, RZ
    0x02d0  ISETP.GE.U32.AND P1, PT, R31, 0x8, PT
    0x02e0  IMAD.WIDE.U32 R4, R2, R61, R4
    0x02f0  SHF.R.S32.HI R36, RZ, 0x1f, R110
    0x0300  IADD.64 R6, R6, UR8
    0x0310  IMAD R2, R20, R2, RZ
    0x0320  LEA R34, P0, R4, UR6, 0x2
    0x0330  IMAD R36, R36, R3, RZ
    0x0340  IMAD.WIDE.U32 R6, R3, R110, R6
    0x0350  IADD3 R2, PT, PT, R5, R2, RZ
    0x0360  IADD3 R37, PT, PT, R7, R36, RZ
    0x0370  LEA.HI.X R35, R4, UR7, R2, 0x2, P0
    0x0380  MOV R36, R6
    0x0390  @!P1 BRA 0x5b0
    0x03a0  IMAD.WIDE R32, R61.reuse, 0x8, R34
    0x03b0  LDG.E.NA.64.CONSTANT R106, desc[UR16][R36.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x03c0  IMAD.WIDE R2, R110, 0x8, R36
    0x03d0  LDG.E.CONSTANT R34, desc[UR16][R34.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x03e0  IMAD.WIDE R6, R61.reuse, 0x8, R32
    0x03f0  LDG.E.NA.64.CONSTANT R102, desc[UR16][R36.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0400  LDG.E.CONSTANT R32, desc[UR16][R32.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0410  IMAD.WIDE R28, R61, 0x8, R6
    0x0420  LDG.E.CONSTANT R30, desc[UR16][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0430  IMAD.WIDE R26, R61, 0x8, R28
    0x0440  LDG.E.NA.64.CONSTANT R94, desc[UR16][R36.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0450  LDG.E.CONSTANT R28, desc[UR16][R28.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0460  IMAD.WIDE R4, R61, 0x8, R26
    0x0470  LDG.E.CONSTANT R26, desc[UR16][R26.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0480  IMAD.WIDE R22, R61, 0x8, R4
    0x0490  LDG.E.CONSTANT R24, desc[UR16][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x04a0  LDG.E.NA.64.CONSTANT R90, desc[UR16][R36.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04b0  IMAD.WIDE R20, R61, 0x8, R22
    0x04c0  LDG.E.CONSTANT R22, desc[UR16][R22.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x04d0  LDG.E.CONSTANT R20, desc[UR16][R20.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x04e0  LDG.E.NA.64.CONSTANT R86, desc[UR16][R36.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04f0  LDG.E.NA.64.CONSTANT R82, desc[UR16][R36.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0500  LDG.E.NA.64.CONSTANT R78, desc[UR16][R36.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0510  LDG.E.NA.64.CONSTANT R98, desc[UR16][R36.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0520  LDG.E.NA.64.CONSTANT R104, desc[UR16][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0530  LDG.E.NA.64.CONSTANT R100, desc[UR16][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0540  LDG.E.NA.64.CONSTANT R92, desc[UR16][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0550  LDG.E.NA.64.CONSTANT R88, desc[UR16][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0560  LDG.E.NA.64.CONSTANT R84, desc[UR16][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0570  LDG.E.NA.64.CONSTANT R80, desc[UR16][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0580  LDG.E.NA.64.CONSTANT R76, desc[UR16][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0590  LDG.E.NA.64.CONSTANT R96, desc[UR16][R2.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x05a0  BRA 0x870
    0x05b0  ISETP.GE.U32.AND P5, PT, R31.reuse, 0x3, PT
    0x05c0  ISETP.GE.U32.AND P2, PT, R31.reuse, 0x6, PT
    0x05d0  ISETP.NE.U32.AND P1, PT, R31.reuse, 0x7, PT
    0x05e0  ISETP.GE.U32.AND P4, PT, R31.reuse, 0x4, PT
    0x05f0  ISETP.GE.U32.AND P3, PT, R31.reuse, 0x5, PT
    0x0600  ISETP.NE.U32.AND P6, PT, R31, 0x1, PT
    0x0610  MOV R18, R34.reuse
    0x0620  MOV R19, R35.reuse
    0x0630  LDG.E.NA.64.CONSTANT R106, desc[UR16][R36.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0640  @P5 LEA R16, P0, R61.reuse, R34.reuse, 0x4
    0x0650  @P2 IMAD R3, R20.reuse, 0x28, RZ
    0x0660  @P5 LDG.E.NA.64.CONSTANT R94, desc[UR16][R36.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0670  @!P1 IMAD R2, R20, 0x30, RZ
    0x0680  @P5 LEA.HI.X R17, R61.reuse, R35, R20, 0x4, P0
    0x0690  @P2 IMAD.WIDE.U32 R10, R61.reuse, 0x28, R18.reuse
    0x06a0  @P3 LEA R12, P0, R61.reuse, R34, 0x5
    0x06b0  @P3 LDG.E.NA.64.CONSTANT R86, desc[UR16][R36.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x06c0  @!P1 IMAD.WIDE.U32 R8, R61, 0x30, R18
    0x06d0  @P4 LDG.E.NA.64.CONSTANT R90, desc[UR16][R36.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x06e0  @P4 IMAD R4, R20, 0x18, RZ
    0x06f0  @P4 IMAD.WIDE.U32 R14, R61, 0x18, R18
    0x0700  @P2 IADD3 R11, PT, PT, R11, R3, RZ
    0x0710  @!P1 IADD3 R9, PT, PT, R9, R2, RZ
    0x0720  @P3 LEA.HI.X R13, R61.reuse, R35, R20, 0x5, P0
    0x0730  @P6 IMAD.WIDE R6, R61, 0x8, R18
    0x0740  @P4 IADD3 R15, PT, PT, R15, R4, RZ
    0x0750  LDG.E.CONSTANT R34, desc[UR16][R18.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0760  IMAD.WIDE R2, R110, 0x8, R36
    0x0770  @P6 LDG.E.CONSTANT R32, desc[UR16][R6.64]   <- GLOBAL_READ_WEIGHT_MERGED (addr/guard <- DRV:0x358,P#2:T,P#3:T,P#8:I,P#9:I,SR)
    0x0780  @P5 LDG.E.CONSTANT R30, desc[UR16][R16.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0790  @P3 LDG.E.CONSTANT R26, desc[UR16][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x07a0  @P4 LDG.E.CONSTANT R28, desc[UR16][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x07b0  @P2 LDG.E.CONSTANT R24, desc[UR16][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x07c0  @!P1 LDG.E.CONSTANT R22, desc[UR16][R8.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x07d0  @P2 LDG.E.NA.64.CONSTANT R82, desc[UR16][R36.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07e0  @P6 LDG.E.NA.64.CONSTANT R102, desc[UR16][R36.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07f0  @!P1 LDG.E.NA.64.CONSTANT R78, desc[UR16][R36.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0800  @P5 LDG.E.NA.64.CONSTANT R92, desc[UR16][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0810  @P3 LDG.E.NA.64.CONSTANT R84, desc[UR16][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0820  @P4 LDG.E.NA.64.CONSTANT R88, desc[UR16][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0830  @P2 LDG.E.NA.64.CONSTANT R80, desc[UR16][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0840  @P6 LDG.E.NA.64.CONSTANT R100, desc[UR16][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0850  @!P1 LDG.E.NA.64.CONSTANT R76, desc[UR16][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0860  LDG.E.NA.64.CONSTANT R104, desc[UR16][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0870  LDCU UR5, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0x0880  ISETP.GT.AND P0, PT, R53, 0xf, PT
    0x0890  UISETP.NE.U32.AND UP0, UPT, UR5, URZ, UPT
    0x08a0  BRA.U !UP0, 0x8e0   <- BRANCH (pred <- P#14:I)
    0x08b0  ISETP.NE.U32.AND P1, PT, R49, RZ, PT
    0x08c0  ACQBULK
    0x3d80  LDCU UR5, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0x3d90  ISETP.GE.AND P0, PT, R108, R25, PT
    0x3da0  UISETP.NE.U32.AND UP0, UPT, UR5, URZ, UPT
    0x3db0  BRA.U !UP0, 0x3df0   <- BRANCH (pred <- P#14:I)
    0x3dc0  ISETP.NE.U32.AND P1, PT, R49, RZ, PT
    0x3dd0  ACQBULK
    0x66f0  LDCU UR5, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0x6700  ISETP.NE.U32.AND P0, PT, RZ, UR5, PT
    0x6720  ISETP.NE.U32.AND P0, PT, R49, RZ, PT
    0x6730  ACQBULK

## dense_smallm_prequant_m16_rt1_sm120.cubin :: kernel_cutlass__dense_smallm_prequant_m16_rt1_kernel_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16_0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/16, #7:0x70/4, #8:0x74/4, #9:0x78/4, #10:0x7c/4, #11:0x80/4, #12:0x84/4, #13:0x88/4, #14:0x8c/4
- allowed weight tensors: [2, 3]; pdl param p+0x8c(#14); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_smallm_prequant_m8_rt1_sm120.cubin :: kernel_cutlass__dense_smallm_prequant_m8_rt1_kernel_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16g_1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/16, #7:0x70/4, #8:0x74/4, #9:0x78/4, #10:0x7c/4, #11:0x80/4, #12:0x84/4, #13:0x88/4, #14:0x8c/4
- allowed weight tensors: [2, 3]; pdl param p+0x8c(#14); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (146, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  LDCU UR5, c[0x0][0x3f8]   <- PARAM_READ (P#9:I)
    0x0020  S2R R68, SR_CgaCtaId
    0x0030  S2UR UR4, SR_CTAID.X
    0x0040  MOV R0, 0x400
    0x0050  LDCU.64 UR6, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x0060  S2R R66, SR_TID.X
    0x0070  LDC R120, c[0x0][0x3f4]   <- PARAM_READ (P#8:I)
    0x0080  MOV R146, UR5
    0x0090  LDC R67, c[0x0][0x370]   <- PARAM_READ (DRV:0x370)
    0x00a0  SHF.R.S32.HI R72, RZ, 0x5, R146
    0x00b0  MOV R110, UR4
    0x00c0  ISETP.GT.AND P0, PT, R72, 0xa0, PT
    0x00d0  LEA R68, R68, R0, 0x18
    0x00e0  SHF.R.S32.HI R111, RZ, 0x4, R120
    0x00f0  SHF.R.U32.HI R69, RZ, 0x5, R66
    0x0100  LOP3.LUT R70, R66, 0x1f, RZ, 0xc0, !PT
    0x0110  IADD3 R71, PT, PT, R68, 0xa100, RZ
    0x0120  @P0 BRA 0x5c00
    0x0130  IADD3 R2, PT, PT, -R69, R72, RZ
    0x0140  IADD3 R0, PT, PT, R2.reuse, 0x7, RZ
    0x0150  ISETP.GT.AND P0, PT, R2, RZ, PT
    0x0160  SHF.R.S32.HI R0, RZ, 0x3, R0
    0x0170  SEL R112, R0, RZ, P0
    0x0180  ISETP.GE.AND P0, PT, R112, 0x1, PT
    0x0190  ISETP.GE.OR P0, PT, R110, R111, !P0
    0x01a0  @P0 BRA 0x820
    0x01b0  LDCU.64 UR8, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0x01c0  SHF.R.U32.HI R4, RZ, 0x2, R70
    0x01d0  IMAD.SHL.U32 R2, R66, 0x8, RZ
    0x01e0  SHF.R.U32.HI R0, RZ, 0x7, R66
    0x01f0  LDCU.64 UR4, c[0x0][0x3b0]   <- PARAM_READ (P#3:T)
    0x0200  MOV R3, RZ
    0x0210  IMAD R4, R110, 0x10, R4
    0x0220  LOP3.LUT R6, R2, 0x18, RZ, 0xc0, !PT
    0x0230  SHF.R.S32.HI R8, RZ, 0x1f, R120
    0x0240  LOP3.LUT R2, R4, 0x8, R2, 0xf8, !PT
    0x0250  LOP3.LUT R6, R6, 0xe0, R66, 0xf8, !PT
    0x0260  MOV R7, RZ
    0x0270  ISETP.GE.U32.AND P1, PT, R112, 0x8, PT
    0x0280  IMAD.WIDE.U32 R2, R0, R120, R2
    0x0290  SHF.R.S32.HI R26, RZ, 0x1f, R146
    0x02a0  IADD.64 R6, R6, UR8
    0x02b0  IMAD R0, R8, R0, RZ
    0x02c0  LEA R16, P0, R2, UR4, 0x2
    0x02d0  IMAD R26, R26, R4, RZ
    0x02e0  IMAD.WIDE.U32 R6, R4, R146, R6
    0x02f0  IADD3 R0, PT, PT, R3, R0, RZ
    0x0300  IADD3 R27, PT, PT, R7, R26, RZ
    0x0310  LEA.HI.X R17, R2, UR5, R0, 0x2, P0
    0x0320  MOV R26, R6
    0x0330  @!P1 BRA 0x550
    0x0340  IMAD.WIDE R12, R120.reuse, 0x8, R16
    0x0350  LDG.E.NA.64.CONSTANT R64, desc[UR6][R26.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0360  LDG.E.CONSTANT R15, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0370  IMAD.WIDE R10, R120, 0x8, R12
    0x0380  LDG.E.CONSTANT R16, desc[UR6][R16.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0390  IMAD.WIDE R8, R120, 0x8, R10
    0x03a0  LDG.E.CONSTANT R14, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x03b0  LDG.E.NA.64.CONSTANT R60, desc[UR6][R26.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x03c0  IMAD.WIDE R6, R120, 0x8, R8
    0x03d0  LDG.E.NA.64.CONSTANT R56, desc[UR6][R26.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x03e0  IMAD.WIDE R4, R120, 0x8, R6
    0x03f0  LDG.E.NA.64.CONSTANT R52, desc[UR6][R26.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0400  LDG.E.NA.64.CONSTANT R48, desc[UR6][R26.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0410  IMAD.WIDE R2, R120, 0x8, R4
    0x0420  LDG.E.CONSTANT R13, desc[UR6][R8.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0430  IMAD.WIDE R120, R120, 0x8, R2
    0x0440  LDG.E.CONSTANT R12, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0450  LDG.E.CONSTANT R11, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0460  LDG.E.NA.64.CONSTANT R44, desc[UR6][R26.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0470  LDG.E.NA.64.CONSTANT R40, desc[UR6][R26.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0480  LDG.E.NA.64.CONSTANT R36, desc[UR6][R26.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0490  LDG.E.CONSTANT R9, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x04a0  LDG.E.CONSTANT R8, desc[UR6][R120.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x04b0  IMAD.WIDE R2, R146, 0x8, R26
    0x04c0  LDG.E.NA.64.CONSTANT R62, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04d0  LDG.E.NA.64.CONSTANT R58, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04e0  LDG.E.NA.64.CONSTANT R54, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04f0  LDG.E.NA.64.CONSTANT R50, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0500  LDG.E.NA.64.CONSTANT R46, desc[UR6][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0510  LDG.E.NA.64.CONSTANT R42, desc[UR6][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0520  LDG.E.NA.64.CONSTANT R38, desc[UR6][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0530  LDG.E.NA.64.CONSTANT R34, desc[UR6][R2.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0540  BRA 0x820
    0x0550  ISETP.GE.U32.AND P5, PT, R112.reuse, 0x3, PT
    0x0560  ISETP.GE.U32.AND P4, PT, R112.reuse, 0x4, PT
    0x0570  ISETP.GE.U32.AND P2, PT, R112.reuse, 0x6, PT
    0x0580  ISETP.NE.U32.AND P1, PT, R112.reuse, 0x7, PT
    0x0590  ISETP.GE.U32.AND P3, PT, R112.reuse, 0x5, PT
    0x05a0  ISETP.NE.U32.AND P6, PT, R112, 0x1, PT
    0x05b0  MOV R4, R16.reuse
    0x05c0  MOV R5, R17.reuse
    0x05d0  LDG.E.NA.64.CONSTANT R64, desc[UR6][R26.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x05e0  @P5 LEA R24, P0, R120, R16, 0x4
    0x05f0  @P4 IMAD R3, R8, 0x18, RZ
    0x0600  @P5 LDG.E.NA.64.CONSTANT R56, desc[UR6][R26.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0610  @P4 IMAD.WIDE.U32 R22, R120.reuse, 0x18, R4
    0x0620  @P5 LEA.HI.X R25, R120, R17, R8, 0x4, P0
    0x0630  @P3 LEA R20, P0, R120, R16, 0x5
    0x0640  @P2 IMAD R2, R8, 0x28, RZ
    0x0650  @P3 LDG.E.NA.64.CONSTANT R48, desc[UR6][R26.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0660  @P2 IMAD.WIDE.U32 R18, R120, 0x28, R4.reuse
    0x0670  @P4 IADD3 R23, PT, PT, R23, R3, RZ
    0x0680  @P4 LDG.E.NA.64.CONSTANT R52, desc[UR6][R26.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0690  @!P1 IMAD R0, R8, 0x30, RZ
    0x06a0  @!P1 IMAD.WIDE.U32 R6, R120.reuse, 0x30, R4
    0x06b0  @P2 IADD3 R3, PT, PT, R19, R2, RZ
    0x06c0  LDG.E.CONSTANT R16, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x06d0  @P2 MOV R2, R18
    0x06e0  @P3 LEA.HI.X R21, R120, R17, R8, 0x5, P0
    0x06f0  IMAD.WIDE R18, R146, 0x8, R26
    0x0700  @!P1 IADD3 R7, PT, PT, R7, R0, RZ
    0x0710  @P5 LDG.E.CONSTANT R14, desc[UR6][R24.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0720  @P3 LDG.E.CONSTANT R12, desc[UR6][R20.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0730  @P4 LDG.E.CONSTANT R13, desc[UR6][R22.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0740  @P2 LDG.E.CONSTANT R11, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0750  @!P1 LDG.E.CONSTANT R9, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT_MERGED (addr/guard <- DRV:0x358,P#2:T,P#3:T,P#8:I,P#9:I,SR)
    0x0760  @P6 IMAD.WIDE R4, R120, 0x8, R4
    0x0770  @P2 LDG.E.NA.64.CONSTANT R44, desc[UR6][R26.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0780  @P6 LDG.E.CONSTANT R15, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0790  @P6 LDG.E.NA.64.CONSTANT R60, desc[UR6][R26.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07a0  @!P1 LDG.E.NA.64.CONSTANT R40, desc[UR6][R26.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07b0  @P5 LDG.E.NA.64.CONSTANT R54, desc[UR6][R18.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07c0  @P3 LDG.E.NA.64.CONSTANT R46, desc[UR6][R18.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07d0  @P4 LDG.E.NA.64.CONSTANT R50, desc[UR6][R18.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07e0  @P2 LDG.E.NA.64.CONSTANT R42, desc[UR6][R18.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07f0  @P6 LDG.E.NA.64.CONSTANT R58, desc[UR6][R18.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0800  @!P1 LDG.E.NA.64.CONSTANT R38, desc[UR6][R18.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0810  LDG.E.NA.64.CONSTANT R62, desc[UR6][R18.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0820  LDCU UR4, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0x0830  ISETP.GT.AND P0, PT, R72, 0x1f, PT
    0x0840  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0850  BRA.U !UP0, 0x890   <- BRANCH (pred <- P#14:I)
    0x0860  ISETP.NE.U32.AND P1, PT, R66, RZ, PT
    0x0870  ACQBULK
    0x5c00  LDCU UR4, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0x5c10  IMAD.SHL.U32 R2, R66, 0x2, RZ
    0x5c20  ISETP.GE.AND P0, PT, R110, R111, PT
    0x5c30  IMAD.SHL.U32 R3, R69, 0x8, RZ
    0x5c40  LOP3.LUT R0, R66, 0x1c, RZ, 0xc0, !PT
    0x5c50  LOP3.LUT R2, R3, 0x6, R2, 0xf8, !PT
    0x5c60  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x5c70  BRA.U !UP0, 0x5cb0   <- BRANCH (pred <- P#14:I)
    0x5c80  ISETP.NE.U32.AND P1, PT, R66, RZ, PT
    0x5c90  ACQBULK

## dense_smallm_prequant_m8_rt1_sm120.cubin :: kernel_cutlass__dense_smallm_prequant_m8_rt1_kernel_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16g_0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/16, #7:0x70/4, #8:0x74/4, #9:0x78/4, #10:0x7c/4, #11:0x80/4, #12:0x84/4, #13:0x88/4, #14:0x8c/4
- allowed weight tensors: [2, 3]; pdl param p+0x8c(#14); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_smallm_prequant_m8_sm120.cubin :: kernel_cutlass__dense_smallm_prequant_m8_kernel_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemo_1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/16, #7:0x70/4, #8:0x74/4, #9:0x78/4, #10:0x7c/4, #11:0x80/4, #12:0x84/4, #13:0x88/4, #14:0x8c/4
- allowed weight tensors: [2, 3]; pdl param p+0x8c(#14); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (142, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  LDCU UR5, c[0x0][0x3f8]   <- PARAM_READ (P#9:I)
    0x0020  S2R R19, SR_CgaCtaId
    0x0030  S2UR UR4, SR_CTAID.X
    0x0040  MOV R2, 0x400
    0x0050  LDCU.64 UR6, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x0060  S2R R164, SR_TID.X
    0x0070  LDC R0, c[0x0][0x3f4]   <- PARAM_READ (P#8:I)
    0x0080  MOV R8, UR5
    0x0090  LDC R156, c[0x0][0x370]   <- PARAM_READ (DRV:0x370)
    0x00a0  SHF.R.S32.HI R36, RZ, 0x5, R8
    0x00b0  MOV R165, UR4
    0x00c0  ISETP.GT.AND P0, PT, R36, 0x80, PT
    0x00d0  LEA R19, R19, R2, 0x18
    0x00e0  SHF.R.S32.HI R166, RZ, 0x5, R0
    0x00f0  SHF.R.U32.HI R167, RZ, 0x5, R164
    0x0100  LOP3.LUT R168, R164, 0x1f, RZ, 0xc0, !PT
    0x0110  IADD3 R34, PT, PT, R19, 0x8100, RZ
    0x0120  @P0 BRA 0x5b00
    0x0130  IADD3 R3, PT, PT, -R167, R36, RZ
    0x0140  IADD3 R2, PT, PT, R3.reuse, 0x7, RZ
    0x0150  ISETP.GT.AND P0, PT, R3, RZ, PT
    0x0160  SHF.R.S32.HI R2, RZ, 0x3, R2
    0x0170  SEL R154, R2, RZ, P0
    0x0180  ISETP.GE.AND P0, PT, R154, 0x1, PT
    0x0190  ISETP.GE.OR P0, PT, R165, R166, !P0
    0x01a0  @P0 BRA 0x800
    0x01b0  LDCU.64 UR8, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0x01c0  SHF.R.U32.HI R2, RZ, 0x2, R168
    0x01d0  IMAD.SHL.U32 R4, R164, 0x8, RZ
    0x01e0  SHF.R.U32.HI R7, RZ, 0x7, R164
    0x01f0  LDCU.64 UR4, c[0x0][0x3b0]   <- PARAM_READ (P#3:T)
    0x0200  MOV R5, RZ
    0x0210  IMAD R9, R165, 0x20, R2
    0x0220  LOP3.LUT R11, R4, 0x18, RZ, 0xc0, !PT
    0x0230  SHF.R.S32.HI R3, RZ, 0x1f, R0
    0x0240  LOP3.LUT R4, R9, 0x8, R4, 0xf8, !PT
    0x0250  LOP3.LUT R10, R11, 0xe0, R164, 0xf8, !PT
    0x0260  MOV R11, RZ
    0x0270  ISETP.GE.U32.AND P1, PT, R154, 0x4, PT
    0x0280  IMAD.WIDE.U32 R4, R7, R0, R4
    0x0290  SHF.R.S32.HI R6, RZ, 0x1f, R8
    0x02a0  IADD.64 R10, R10, UR8
    0x02b0  IMAD R7, R3, R7, RZ
    0x02c0  LEA R16, P0, R4, UR4, 0x2
    0x02d0  IMAD R6, R6, R9, RZ
    0x02e0  IMAD.WIDE.U32 R10, R9, R8, R10
    0x02f0  IADD3 R2, PT, PT, R5, R7, RZ
    0x0300  IADD3 R7, PT, PT, R11, R6, RZ
    0x0310  LEA.HI.X R17, R4, UR5, R2, 0x2, P0
    0x0320  MOV R6, R10
    0x0330  @!P1 BRA 0x530
    0x0340  IMAD.WIDE R14, R0, 0x8, R16
    0x0350  LDG.E.CONSTANT R24, desc[UR6][R16.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0360  IMAD.WIDE R10, R8, 0x8, R6
    0x0370  LDG.E.CONSTANT R23, desc[UR6][R16.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0380  IMAD.WIDE R2, R0, 0x8, R14
    0x0390  LDG.E.CONSTANT R27, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x03a0  IMAD.WIDE R4, R8, 0x8, R10
    0x03b0  LDG.E.CONSTANT R26, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x03c0  IMAD.WIDE R12, R0, 0x8, R2
    0x03d0  LDG.E.CONSTANT R21, desc[UR6][R2.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x03e0  LDG.E.CONSTANT R22, desc[UR6][R14.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x03f0  LDG.E.CONSTANT R25, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0400  LDG.E.CONSTANT R20, desc[UR6][R12.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0410  LDG.E.NA.64.CONSTANT R100, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0420  LDG.E.NA.64.CONSTANT R112, desc[UR6][R6.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0430  LDG.E.NA.64.CONSTANT R108, desc[UR6][R6.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0440  IMAD.WIDE R2, R8, 0x8, R4
    0x0450  LDG.E.NA.64.CONSTANT R104, desc[UR6][R6.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0460  LDG.E.NA.64.CONSTANT R98, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0470  LDG.E.NA.64.CONSTANT R110, desc[UR6][R10.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0480  LDG.E.NA.64.CONSTANT R106, desc[UR6][R10.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0490  LDG.E.NA.64.CONSTANT R102, desc[UR6][R10.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04a0  LDG.E.NA.64.CONSTANT R92, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04b0  LDG.E.NA.64.CONSTANT R96, desc[UR6][R4.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04c0  LDG.E.NA.64.CONSTANT R88, desc[UR6][R4.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04d0  LDG.E.NA.64.CONSTANT R84, desc[UR6][R4.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04e0  LDG.E.NA.64.CONSTANT R90, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04f0  LDG.E.NA.64.CONSTANT R94, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0500  LDG.E.NA.64.CONSTANT R86, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0510  LDG.E.NA.64.CONSTANT R62, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0520  BRA 0x800
    0x0530  ISETP.NE.U32.AND P0, PT, R154, 0x2, PT
    0x0540  @P0 BRA 0x660
    0x0550  IMAD.WIDE R10, R8, 0x8, R6
    0x0560  LDG.E.CONSTANT R24, desc[UR6][R16.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0570  IMAD.WIDE R12, R0, 0x8, R16
    0x0580  LDG.E.CONSTANT R23, desc[UR6][R16.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0590  IMAD.WIDE R4, R8.reuse, 0x8, R10
    0x05a0  LDG.E.CONSTANT R27, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x05b0  LDG.E.CONSTANT R22, desc[UR6][R12.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x05c0  IMAD.WIDE R2, R8, 0x8, R4
    0x05d0  LDG.E.NA.64.CONSTANT R100, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x05e0  LDG.E.NA.64.CONSTANT R112, desc[UR6][R6.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x05f0  LDG.E.NA.64.CONSTANT R98, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0600  LDG.E.NA.64.CONSTANT R110, desc[UR6][R10.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0610  LDG.E.NA.64.CONSTANT R92, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0620  LDG.E.NA.64.CONSTANT R96, desc[UR6][R4.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0630  LDG.E.NA.64.CONSTANT R90, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0640  LDG.E.NA.64.CONSTANT R94, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0650  BRA 0x800
    0x0660  ISETP.NE.U32.AND P1, PT, R154.reuse, 0x3, PT
    0x0670  ISETP.NE.U32.AND P2, PT, R154, 0x1, PT
    0x0680  IMAD.WIDE R10, R8.reuse, 0x8, R6
    0x0690  LDG.E.CONSTANT R24, desc[UR6][R16.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x06a0  LDG.E.CONSTANT R23, desc[UR6][R16.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x06b0  IMAD.WIDE R4, R8, 0x8, R10
    0x06c0  LDG.E.NA.64.CONSTANT R100, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x06d0  @!P1 LEA R12, P0, R0.reuse, R16, 0x4
    0x06e0  @P2 IMAD.WIDE R14, R0.reuse, 0x8, R16
    0x06f0  @P2 LDG.E.NA.64.CONSTANT R110, desc[UR6][R10.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0700  @!P1 LEA.HI.X R13, R0, R17, R3, 0x4, P0
    0x0710  IMAD.WIDE R2, R8, 0x8, R4
    0x0720  @P2 LDG.E.CONSTANT R27, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0730  @P2 LDG.E.CONSTANT R22, desc[UR6][R14.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0740  @!P1 LDG.E.CONSTANT R26, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0750  @!P1 LDG.E.CONSTANT R21, desc[UR6][R12.64+0x40]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0760  LDG.E.NA.64.CONSTANT R98, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0770  @!P1 LDG.E.NA.64.CONSTANT R106, desc[UR6][R10.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0780  @P2 LDG.E.NA.64.CONSTANT R112, desc[UR6][R6.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0790  @!P1 LDG.E.NA.64.CONSTANT R108, desc[UR6][R6.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07a0  @P2 LDG.E.NA.64.CONSTANT R96, desc[UR6][R4.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07b0  LDG.E.NA.64.CONSTANT R92, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07c0  @!P1 LDG.E.NA.64.CONSTANT R88, desc[UR6][R4.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07d0  @P2 LDG.E.NA.64.CONSTANT R94, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07e0  LDG.E.NA.64.CONSTANT R90, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x07f0  @!P1 LDG.E.NA.64.CONSTANT R86, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0800  LDCU UR4, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0x0810  ISETP.GT.AND P0, PT, R36, 0x1f, PT
    0x0820  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0830  BRA.U !UP0, 0x870   <- BRANCH (pred <- P#14:I)
    0x0840  ISETP.NE.U32.AND P1, PT, R164, RZ, PT
    0x0850  ACQBULK
    0x5b00  LDCU UR4, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0x5b10  IMAD.SHL.U32 R4, R164, 0x2, RZ
    0x5b20  ISETP.GE.AND P0, PT, R165, R166, PT
    0x5b30  LOP3.LUT R4, R4, 0x6, RZ, 0xc0, !PT
    0x5b40  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x5b50  BRA.U !UP0, 0x5b90   <- BRANCH (pred <- P#14:I)
    0x5b60  ISETP.NE.U32.AND P1, PT, R164, RZ, PT
    0x5b70  ACQBULK

## dense_smallm_prequant_m8_sm120.cubin :: kernel_cutlass__dense_smallm_prequant_m8_kernel_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemo_0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/16, #7:0x70/4, #8:0x74/4, #9:0x78/4, #10:0x7c/4, #11:0x80/4, #12:0x84/4, #13:0x88/4, #14:0x8c/4
- allowed weight tensors: [2, 3]; pdl param p+0x8c(#14); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## dense_smallm_prequant_sm120.cubin :: kernel_cutlass__dense_smallm_prequant_kernel_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi64_1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/16, #7:0x70/4, #8:0x74/4, #9:0x78/4, #10:0x7c/4, #11:0x80/4, #12:0x84/4, #13:0x88/4, #14:0x8c/4
- allowed weight tensors: [2, 3]; pdl param p+0x8c(#14); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (290, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2UR UR10, SR_CTAID.Y
    0x0020  LDCU UR8, c[0x0][0x3f0]   <- PARAM_READ (P#7:I)
    0x0030  S2R R28, SR_CgaCtaId
    0x0040  MOV R3, 0x400
    0x0050  S2R R138, SR_TID.X
    0x0060  LDC R137, c[0x0][0x370]   <- PARAM_READ (DRV:0x370)
    0x0070  USHF.L.U32 UR10, UR10, 0x5, URZ
    0x0080  UIADD3 UR8, UPT, UPT, -UR10, UR8, URZ
    0x0090  UISETP.GE.AND UP0, UPT, UR8, 0x1, UPT
    0x00a0  LEA R28, R28, R3, 0x18
    0x00b0  BRA.U !UP0, 0x16320   <- BRANCH (pred <- P#7:I,SR)
    0x00c0  S2UR UR5, SR_CTAID.X
    0x00d0  LDCU UR4, c[0x0][0x3f8]   <- PARAM_READ (P#9:I)
    0x00e0  SHF.R.U32.HI R133, RZ, 0x5, R138
    0x00f0  LOP3.LUT R132, R138, 0x1f, RZ, 0xc0, !PT
    0x0100  UISETP.GT.U32.AND UP0, UPT, UR8, 0x10, UPT
    0x0110  LDCU.64 UR6, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x0120  LDC R175, c[0x0][0x3f4]   <- PARAM_READ (P#8:I)
    0x0130  UVIMNMX.S32 UR14, UR8, 0x20, UPT
    0x0140  MOV R172, UR4
    0x0150  MOV R139, UR5
    0x0160  SHF.R.S32.HI R134, RZ, 0x5, R172
    0x0170  SHF.R.S32.HI R136, RZ, 0x4, R175
    0x0180  BRA.U UP0, 0x9ea0   <- BRANCH (pred <- P#7:I,SR)
    0x0190  ISETP.GT.AND P0, PT, R134, 0x80, PT
    0x01a0  IADD3 R135, PT, PT, R28, 0x10200, RZ
    0x01b0  @P0 BRA 0x6030
    0x01c0  IADD3 R2, PT, PT, -R133, R134, RZ
    0x01d0  IADD3 R0, PT, PT, R2.reuse, 0x7, RZ
    0x01e0  ISETP.GT.AND P0, PT, R2, RZ, PT
    0x01f0  SHF.R.S32.HI R0, RZ, 0x3, R0
    0x0200  SEL R140, R0, RZ, P0
    0x0210  ISETP.GE.AND P0, PT, R140, 0x1, PT
    0x0220  ISETP.GE.OR P0, PT, R139, R136, !P0
    0x0230  @P0 BRA 0x8d0
    0x0240  LDCU.64 UR8, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0x0250  SHF.R.U32.HI R0, RZ, 0x2, R132
    0x0260  IMAD.SHL.U32 R6, R138, 0x8, RZ
    0x0270  SHF.R.U32.HI R2, RZ, 0x7, R138
    0x0280  LDCU.64 UR4, c[0x0][0x3b0]   <- PARAM_READ (P#3:T)
    0x0290  MOV R7, RZ
    0x02a0  IMAD R3, R139, 0x10, R0
    0x02b0  LOP3.LUT R9, R6, 0x18, RZ, 0xc0, !PT
    0x02c0  SHF.R.S32.HI R0, RZ, 0x1f, R175
    0x02d0  LOP3.LUT R6, R3, 0x8, R6, 0xf8, !PT
    0x02e0  LOP3.LUT R8, R9, 0xe0, R138, 0xf8, !PT
    0x02f0  MOV R9, RZ
    0x0300  ISETP.GE.U32.AND P1, PT, R140, 0x8, PT
    0x0310  IMAD.WIDE.U32 R6, R2, R175, R6
    0x0320  SHF.R.S32.HI R4, RZ, 0x1f, R172
    0x0330  IADD.64 R8, R8, UR8
    0x0340  IMAD R2, R0, R2, RZ
    0x0350  LEA R26, P0, R6, UR4, 0x2
    0x0360  IMAD R4, R4, R3, RZ
    0x0370  IMAD.WIDE.U32 R8, R3, R172, R8
    0x0380  IADD3 R2, PT, PT, R7, R2, RZ
    0x0390  IADD3 R5, PT, PT, R9, R4, RZ
    0x03a0  LEA.HI.X R27, R6, UR5, R2, 0x2, P0
    0x03b0  MOV R4, R8
    0x03c0  @!P1 BRA 0x5e0
    0x03d0  IMAD.WIDE R24, R175.reuse, 0x8, R26
    0x03e0  LDG.E.NA.64.CONSTANT R92, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x03f0  IMAD.WIDE R2, R172, 0x8, R4
    0x0400  LDG.E.CONSTANT R26, desc[UR6][R26.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0410  IMAD.WIDE R22, R175.reuse, 0x8, R24
    0x0420  LDG.E.NA.64.CONSTANT R88, desc[UR6][R4.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0430  LDG.E.CONSTANT R24, desc[UR6][R24.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0440  IMAD.WIDE R20, R175, 0x8, R22
    0x0450  LDG.E.CONSTANT R22, desc[UR6][R22.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0460  IMAD.WIDE R18, R175, 0x8, R20
    0x0470  LDG.E.NA.64.CONSTANT R84, desc[UR6][R4.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0480  LDG.E.CONSTANT R20, desc[UR6][R20.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0490  IMAD.WIDE R16, R175, 0x8, R18
    0x04a0  LDG.E.CONSTANT R18, desc[UR6][R18.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x04b0  IMAD.WIDE R14, R175, 0x8, R16
    0x04c0  LDG.E.NA.64.CONSTANT R80, desc[UR6][R4.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x04d0  LDG.E.CONSTANT R16, desc[UR6][R16.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x04e0  IMAD.WIDE R12, R175, 0x8, R14
    0x04f0  LDG.E.CONSTANT R14, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0500  LDG.E.CONSTANT R12, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0510  LDG.E.NA.64.CONSTANT R76, desc[UR6][R4.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0520  LDG.E.NA.64.CONSTANT R72, desc[UR6][R4.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0530  LDG.E.NA.64.CONSTANT R68, desc[UR6][R4.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0540  LDG.E.NA.64.CONSTANT R64, desc[UR6][R4.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0550  LDG.E.NA.64.CONSTANT R90, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0560  LDG.E.NA.64.CONSTANT R86, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0570  LDG.E.NA.64.CONSTANT R82, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0580  LDG.E.NA.64.CONSTANT R78, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0590  LDG.E.NA.64.CONSTANT R74, desc[UR6][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x05a0  LDG.E.NA.64.CONSTANT R70, desc[UR6][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x05b0  LDG.E.NA.64.CONSTANT R66, desc[UR6][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x05c0  LDG.E.NA.64.CONSTANT R62, desc[UR6][R2.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x05d0  BRA 0x8d0
    0x05e0  ISETP.GE.U32.AND P5, PT, R140.reuse, 0x3, PT
    0x05f0  ISETP.GE.U32.AND P4, PT, R140.reuse, 0x4, PT
    0x0600  ISETP.GE.U32.AND P2, PT, R140.reuse, 0x6, PT
    0x0610  ISETP.NE.U32.AND P1, PT, R140.reuse, 0x7, PT
    0x0620  ISETP.GE.U32.AND P3, PT, R140.reuse, 0x5, PT
    0x0630  ISETP.NE.U32.AND P6, PT, R140, 0x1, PT
    0x0640  MOV R10, R26.reuse
    0x0650  MOV R11, R27.reuse
    0x0660  LDG.E.NA.64.CONSTANT R92, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0670  @P5 LEA R22, P0, R175.reuse, R26.reuse, 0x4
    0x0680  @P4 IMAD R20, R0.reuse, 0x18, RZ
    0x0690  @P5 LDG.E.NA.64.CONSTANT R84, desc[UR6][R4.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x06a0  @P2 IMAD R16, R0.reuse, 0x28, RZ
    0x06b0  @P5 LEA.HI.X R23, R175.reuse, R27, R0, 0x4, P0
    0x06c0  @!P1 IMAD R14, R0, 0x30, RZ
    0x06d0  @P3 LEA R18, P0, R175.reuse, R26, 0x5
    0x06e0  @P4 IMAD.WIDE.U32 R8, R175.reuse, 0x18, R10.reuse
    0x06f0  LDG.E.CONSTANT R26, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0x0700  @P2 IMAD.WIDE.U32 R6, R175.reuse, 0x28, R10.reuse
    0x0710  @P6 LDG.E.NA.64.CONSTANT R88, desc[UR6][R4.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0720  @!P1 IMAD.WIDE.U32 R2, R175, 0x30, R10
    0x0730  @P4 IADD3 R21, PT, PT, R9, R20, RZ
    0x0740  @P2 IADD3 R17, PT, PT, R7, R16, RZ
    0x0750  @P4 MOV R20, R8
    0x0760  @P6 IMAD.WIDE R24, R175, 0x8, R10
    0x0770  @!P1 IADD3 R15, PT, PT, R3, R14, RZ
    0x0780  @P2 MOV R16, R6
    0x0790  @!P1 MOV R14, R2
    0x07a0  @P3 LEA.HI.X R19, R175, R27, R0, 0x5, P0
    0x07b0  IMAD.WIDE R2, R172, 0x8, R4
    0x07c0  @P6 LDG.E.CONSTANT R24, desc[UR6][R24.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x07d0  @P5 LDG.E.CONSTANT R22, desc[UR6][R22.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x07e0  @P3 LDG.E.CONSTANT R18, desc[UR6][R18.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x07f0  @P4 LDG.E.CONSTANT R20, desc[UR6][R20.64]   <- GLOBAL_READ_WEIGHT_MERGED (addr/guard <- DRV:0x358,P#2:T,P#3:T,P#8:I,P#9:I,SR)
    0x0800  @P2 LDG.E.CONSTANT R16, desc[UR6][R16.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0810  @!P1 LDG.E.CONSTANT R14, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0x0820  @P6 LDG.E.NA.64.CONSTANT R86, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0830  @P5 LDG.E.NA.64.CONSTANT R82, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0840  @P4 LDG.E.NA.64.CONSTANT R78, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0850  @P3 LDG.E.NA.64.CONSTANT R74, desc[UR6][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0860  @P2 LDG.E.NA.64.CONSTANT R70, desc[UR6][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0870  LDG.E.NA.64.CONSTANT R90, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0880  @!P1 LDG.E.NA.64.CONSTANT R66, desc[UR6][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x0890  @P4 LDG.E.NA.64.CONSTANT R80, desc[UR6][R4.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x08a0  @P3 LDG.E.NA.64.CONSTANT R76, desc[UR6][R4.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x08b0  @P2 LDG.E.NA.64.CONSTANT R72, desc[UR6][R4.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x08c0  @!P1 LDG.E.NA.64.CONSTANT R68, desc[UR6][R4.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0x08d0  LDCU UR4, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0x08e0  ISETP.GT.AND P0, PT, R134, 0x1f, PT
    0x08f0  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0900  BRA.U !UP0, 0x940   <- BRANCH (pred <- P#14:I)
    0x0910  ISETP.NE.U32.AND P1, PT, R138, RZ, PT
    0x0920  ACQBULK
    0x6030  LDCU UR4, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0x6040  IMAD.SHL.U32 R2, R138.reuse, 0x2, RZ
    0x6050  ISETP.GE.AND P0, PT, R139, R136, PT
    0x6060  LOP3.LUT R0, R138, 0x1c, RZ, 0xc0, !PT
    0x6070  LOP3.LUT R2, R2, 0x6, RZ, 0xc0, !PT
    0x6080  IMAD R3, R133, 0x10, R2
    0x6090  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x60a0  BRA.U !UP0, 0x60e0   <- BRANCH (pred <- P#14:I)
    0x60b0  ISETP.NE.U32.AND P1, PT, R138, RZ, PT
    0x60c0  ACQBULK
    0x9ea0  ISETP.GT.AND P0, PT, R134, 0x40, PT
    0x9eb0  IADD3 R16, PT, PT, R28.reuse, 0x10400, RZ
    0x9ec0  IADD3 R0, PT, PT, R28, 0x10c00, RZ
    0x9ed0  @P0 BRA 0x10c80
    0x9ee0  IADD3 R3, PT, PT, -R133, R134, RZ
    0x9ef0  IADD3 R2, PT, PT, R3.reuse, 0x7, RZ
    0x9f00  ISETP.GT.AND P0, PT, R3, RZ, PT
    0x9f10  SHF.R.S32.HI R2, RZ, 0x3, R2
    0x9f20  SEL R29, R2, RZ, P0
    0x9f30  ISETP.GE.AND P0, PT, R29, 0x1, PT
    0x9f40  ISETP.GE.OR P0, PT, R139, R136, !P0
    0x9f50  @P0 BRA 0xa5f0
    0x9f60  LDCU.64 UR8, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0x9f70  SHF.R.U32.HI R2, RZ, 0x2, R132
    0x9f80  IMAD.SHL.U32 R6, R138, 0x8, RZ
    0x9f90  SHF.R.U32.HI R3, RZ, 0x7, R138
    0x9fa0  LDCU.64 UR4, c[0x0][0x3b0]   <- PARAM_READ (P#3:T)
    0x9fb0  MOV R7, RZ
    0x9fc0  IMAD R5, R139, 0x10, R2
    0x9fd0  LOP3.LUT R9, R6, 0x18, RZ, 0xc0, !PT
    0x9fe0  SHF.R.S32.HI R2, RZ, 0x1f, R175
    0x9ff0  LOP3.LUT R6, R5, 0x8, R6, 0xf8, !PT
    0xa000  LOP3.LUT R8, R9, 0xe0, R138, 0xf8, !PT
    0xa010  MOV R9, RZ
    0xa020  ISETP.GE.U32.AND P0, PT, R29, 0x8, PT
    0xa030  IMAD.WIDE.U32 R6, R3, R175, R6
    0xa040  SHF.R.S32.HI R4, RZ, 0x1f, R172
    0xa050  IADD.64 R8, R8, UR8
    0xa060  IMAD R3, R2, R3, RZ
    0xa070  LEA R12, P1, R6, UR4, 0x2
    0xa080  IMAD R4, R4, R5, RZ
    0xa090  IMAD.WIDE.U32 R8, R5, R172, R8
    0xa0a0  IADD3 R3, PT, PT, R7, R3, RZ
    0xa0b0  IADD3 R5, PT, PT, R9, R4, RZ
    0xa0c0  LEA.HI.X R13, R6, UR5, R3, 0x2, P1
    0xa0d0  MOV R4, R8
    0xa0e0  @!P0 BRA 0xa300
    0xa0f0  IMAD.WIDE R22, R175.reuse, 0x8, R12
    0xa100  LDG.E.CONSTANT R127, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0xa110  IMAD.WIDE R2, R172, 0x8, R4
    0xa120  LDG.E.CONSTANT R126, desc[UR6][R22.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0xa130  IMAD.WIDE R20, R175.reuse, 0x8, R22
    0xa140  LDG.E.NA.64.CONSTANT R50, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa150  LDG.E.CONSTANT R125, desc[UR6][R20.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0xa160  IMAD.WIDE R18, R175, 0x8, R20
    0xa170  LDG.E.NA.64.CONSTANT R46, desc[UR6][R4.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa180  IMAD.WIDE R14, R175, 0x8, R18
    0xa190  LDG.E.CONSTANT R124, desc[UR6][R18.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0xa1a0  LDG.E.CONSTANT R123, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0xa1b0  IMAD.WIDE R10, R175, 0x8, R14
    0xa1c0  LDG.E.NA.64.CONSTANT R42, desc[UR6][R4.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa1d0  IMAD.WIDE R6, R175, 0x8, R10
    0xa1e0  LDG.E.CONSTANT R122, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0xa1f0  LDG.E.CONSTANT R121, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0xa200  IMAD.WIDE R8, R175, 0x8, R6
    0xa210  LDG.E.NA.64.CONSTANT R38, desc[UR6][R4.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa220  LDG.E.CONSTANT R120, desc[UR6][R8.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0xa230  LDG.E.NA.64.CONSTANT R34, desc[UR6][R4.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa240  LDG.E.NA.64.CONSTANT R30, desc[UR6][R4.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa250  LDG.E.NA.64.CONSTANT R24, desc[UR6][R4.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa260  LDG.E.NA.64.CONSTANT R20, desc[UR6][R4.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa270  LDG.E.NA.64.CONSTANT R48, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa280  LDG.E.NA.64.CONSTANT R44, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa290  LDG.E.NA.64.CONSTANT R40, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa2a0  LDG.E.NA.64.CONSTANT R36, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa2b0  LDG.E.NA.64.CONSTANT R32, desc[UR6][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa2c0  LDG.E.NA.64.CONSTANT R26, desc[UR6][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa2d0  LDG.E.NA.64.CONSTANT R22, desc[UR6][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa2e0  LDG.E.NA.64.CONSTANT R18, desc[UR6][R2.64+0x700]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa2f0  BRA 0xa5f0
    0xa300  ISETP.GE.U32.AND P4, PT, R29.reuse, 0x3, PT
    0xa310  ISETP.GE.U32.AND P3, PT, R29.reuse, 0x4, PT
    0xa320  ISETP.GE.U32.AND P1, PT, R29.reuse, 0x6, PT
    0xa330  ISETP.NE.U32.AND P0, PT, R29.reuse, 0x7, PT
    0xa340  ISETP.GE.U32.AND P2, PT, R29.reuse, 0x5, PT
    0xa350  ISETP.NE.U32.AND P5, PT, R29, 0x1, PT
    0xa360  MOV R26, R12.reuse
    0xa370  MOV R27, R13
    0xa380  LDG.E.NA.64.CONSTANT R50, desc[UR6][R4.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa390  LDG.E.CONSTANT R127, desc[UR6][R26.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,SR)
    0xa3a0  @P4 LEA R14, P6, R175, R12, 0x4
    0xa3b0  @P3 IMAD R10, R2, 0x18, RZ
    0xa3c0  @P1 IMAD R8, R2.reuse, 0x28, RZ
    0xa3d0  @P4 LEA.HI.X R15, R175.reuse, R13, R2, 0x4, P6
    0xa3e0  @!P0 IMAD R6, R2, 0x30, RZ
    0xa3f0  @P2 LEA R12, P6, R175.reuse, R12, 0x5
    0xa400  @P3 IMAD.WIDE.U32 R24, R175.reuse, 0x18, R26.reuse
    0xa410  @P5 LDG.E.NA.64.CONSTANT R46, desc[UR6][R4.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa420  @P1 IMAD.WIDE.U32 R22, R175.reuse, 0x28, R26.reuse
    0xa430  @P4 LDG.E.NA.64.CONSTANT R42, desc[UR6][R4.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa440  @!P0 IMAD.WIDE.U32 R20, R175, 0x30, R26
    0xa450  @P3 IADD3 R11, PT, PT, R10, R25, RZ
    0xa460  @P1 IADD3 R9, PT, PT, R8, R23, RZ
    0xa470  @P2 LEA.HI.X R13, R175.reuse, R13, R2, 0x5, P6
    0xa480  @P5 IMAD.WIDE R18, R175, 0x8, R26
    0xa490  @!P0 IADD3 R7, PT, PT, R6, R21, RZ
    0xa4a0  @P3 MOV R10, R24
    0xa4b0  @P1 MOV R8, R22
    0xa4c0  @!P0 MOV R6, R20
    0xa4d0  IMAD.WIDE R2, R172, 0x8, R4
    0xa4e0  @P5 LDG.E.CONSTANT R126, desc[UR6][R18.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0xa4f0  @P4 LDG.E.CONSTANT R125, desc[UR6][R14.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0xa500  @P2 LDG.E.CONSTANT R123, desc[UR6][R12.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0xa510  @P3 LDG.E.CONSTANT R124, desc[UR6][R10.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0xa520  @P1 LDG.E.CONSTANT R122, desc[UR6][R8.64]   <- GLOBAL_READ_WEIGHT_MERGED (addr/guard <- DRV:0x358,P#2:T,P#3:T,P#8:I,P#9:I,SR)
    0xa530  @!P0 LDG.E.CONSTANT R121, desc[UR6][R6.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#3:T,P#8:I,P#9:I,SR)
    0xa540  @P5 LDG.E.NA.64.CONSTANT R44, desc[UR6][R2.64+0x100]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa550  @P4 LDG.E.NA.64.CONSTANT R40, desc[UR6][R2.64+0x200]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa560  @P3 LDG.E.NA.64.CONSTANT R36, desc[UR6][R2.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa570  @P2 LDG.E.NA.64.CONSTANT R32, desc[UR6][R2.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa580  @P1 LDG.E.NA.64.CONSTANT R26, desc[UR6][R2.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa590  LDG.E.NA.64.CONSTANT R48, desc[UR6][R2.64]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa5a0  @!P0 LDG.E.NA.64.CONSTANT R22, desc[UR6][R2.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa5b0  @P3 LDG.E.NA.64.CONSTANT R38, desc[UR6][R4.64+0x300]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa5c0  @P2 LDG.E.NA.64.CONSTANT R34, desc[UR6][R4.64+0x400]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa5d0  @P1 LDG.E.NA.64.CONSTANT R30, desc[UR6][R4.64+0x500]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa5e0  @!P0 LDG.E.NA.64.CONSTANT R24, desc[UR6][R4.64+0x600]   <- GLOBAL_READ_WEIGHT (addr/guard <- DRV:0x358,P#2:T,P#9:I,SR)
    0xa5f0  LDCU UR4, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0xa600  ISETP.GT.AND P1, PT, R134, 0xf, PT
    0xa610  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0xa620  BRA.U !UP0, 0xa660   <- BRANCH (pred <- P#14:I)
    0xa630  ISETP.NE.U32.AND P0, PT, R138, RZ, PT
    0xa640  ACQBULK
    0x10c80  LDCU UR4, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0x10c90  ISETP.GE.AND P0, PT, R139, R136, PT
    0x10ca0  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x10cb0  BRA.U !UP0, 0x10cf0   <- BRANCH (pred <- P#14:I)
    0x10cc0  ISETP.NE.U32.AND P1, PT, R138, RZ, PT
    0x10cd0  ACQBULK
    0x16320  LDCU UR4, c[0x0][0x40c]   <- PARAM_READ (P#14:I)
    0x16330  ISETP.NE.U32.AND P0, PT, RZ, UR4, PT
    0x16350  ISETP.NE.U32.AND P0, PT, R138, RZ, PT
    0x16360  ACQBULK

## dense_smallm_prequant_sm120.cubin :: kernel_cutlass__dense_smallm_prequant_kernel_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri8gmemalign16oi641_tensorptri32gmemoi641_tensorptri16gmemoi641_tensorptri16gmemoi64_0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/16, #7:0x70/4, #8:0x74/4, #9:0x78/4, #10:0x7c/4, #11:0x80/4, #12:0x84/4, #13:0x88/4, #14:0x8c/4
- allowed weight tensors: [2, 3]; pdl param p+0x8c(#14); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## moe_combine_sm120.cubin :: kernel_cutlass_moe_combine_sm120_kernel_tensorptri64gmemalign16oi641_tensorptri32gmemoi641_tensorptrf32gmemoi641_tensorptri64gmemalign16oi641_tensorptri64gmemalign16oi641_tensorptrf32gmem_1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4
- allowed weight tensors: none; pdl param p+0x74(#11); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (18, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R3, SR_TID.X
    0x0020  S2UR UR8, SR_CTAID.X
    0x0030  LDCU UR4, c[0x0][0x3f4]   <- PARAM_READ (P#11:I)
    0x0040  LDCU UR5, c[0x0][0x3e0]   <- PARAM_READ (P#6:I)
    0x0050  LDC R2, c[0x0][0x3e8]   <- PARAM_READ (P#8:I)
    0x0060  LDCU.64 UR6, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x0070  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0080  UIMAD.WIDE.U32 UR8, UR8, 0x100, URZ
    0x0090  MOV.64 R4, UR8
    0x00a0  LOP3.LUT R0, R3, UR8, RZ, 0xfc, !PT
    0x00b0  SHF.R.S32.HI R2, RZ, 0x3, R2
    0x00c0  MOV R4, R0
    0x00d0  IMAD.WIDE R6, R2, UR5, RZ
    0x00e0  ISETP.GE.S64.AND P0, PT, R4, R6, PT
    0x00f0  BRA.U !UP0, 0x130   <- BRANCH (pred <- P#11:I)
    0x0100  ISETP.NE.U32.AND P1, PT, R3, RZ, PT
    0x0110  ACQBULK

## moe_combine_sm120.cubin :: kernel_cutlass_moe_combine_sm120_kernel_tensorptri64gmemalign16oi641_tensorptri32gmemoi641_tensorptrf32gmemoi641_tensorptri64gmemalign16oi641_tensorptri64gmemalign16oi641_tensorptrf32gmem_0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4
- allowed weight tensors: none; pdl param p+0x74(#11); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## moe_combine_small_sm120.cubin :: kernel_cutlass_moe_combine_small_sm120_kernel_tensorptri64gmemalign16oi641_tensorptri32gmemoi641_tensorptrf32gmemoi641_tensorptri64gmemalign16oi641_tensorptri64gmemalign16oi641_tensorptrf_1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4
- allowed weight tensors: none; pdl param p+0x74(#11); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (18, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R3, SR_TID.X
    0x0020  S2UR UR8, SR_CTAID.X
    0x0030  LDCU UR4, c[0x0][0x3f4]   <- PARAM_READ (P#11:I)
    0x0040  LDCU UR5, c[0x0][0x3e0]   <- PARAM_READ (P#6:I)
    0x0050  LDC R2, c[0x0][0x3e8]   <- PARAM_READ (P#8:I)
    0x0060  LDCU.64 UR6, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x0070  UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT
    0x0080  UIMAD.WIDE.U32 UR8, UR8, 0x80, URZ
    0x0090  MOV.64 R20, UR8
    0x00a0  LOP3.LUT R0, R3, UR8, RZ, 0xfc, !PT
    0x00b0  SHF.R.S32.HI R2, RZ, 0x3, R2
    0x00c0  MOV R20, R0
    0x00d0  IMAD.WIDE R26, R2, UR5, RZ
    0x00e0  ISETP.GE.S64.AND P0, PT, R20, R26, PT
    0x00f0  BRA.U !UP0, 0x130   <- BRANCH (pred <- P#11:I)
    0x0100  ISETP.NE.U32.AND P1, PT, R3, RZ, PT
    0x0110  ACQBULK

## moe_combine_small_sm120.cubin :: kernel_cutlass_moe_combine_small_sm120_kernel_tensorptri64gmemalign16oi641_tensorptri32gmemoi641_tensorptrf32gmemoi641_tensorptri64gmemalign16oi641_tensorptri64gmemalign16oi641_tensorptrf_0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/16, #5:0x50/16, #6:0x60/4, #7:0x64/4, #8:0x68/4, #9:0x6c/4, #10:0x70/4, #11:0x74/4
- allowed weight tensors: none; pdl param p+0x74(#11); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## quantize_1x32_grouped_gather_sm120.cubin :: kernel_cutlass__quantize_1x32_grouped_gather_kernel_tensorptri64gmemoi641_tensorptri32gmemoi641_tensorptri32gmemoi641_tensorptri32gmemoi641__________1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/4, #5:0x44/4, #6:0x48/4, #7:0x4c/4, #8:0x50/4, #9:0x54/4, #10:0x58/4, #11:0x5c/4, #12:0x60/4
- allowed weight tensors: none; pdl param p+0x60(#12); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (22, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  S2R R25, SR_TID.X
    0x0020  LDCU UR6, c[0x0][0x3e0]   <- PARAM_READ (P#12:I)
    0x0030  LDC R16, c[0x0][0x370]   <- PARAM_READ (DRV:0x370)
    0x0040  S2R R7, SR_CTAID.X
    0x0050  LDCU UR7, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0x0060  LDCU UR8, c[0x0][0x380]   <- PARAM_READ (P#0:T)
    0x0070  LDC R0, c[0x0][0x3d0]   <- PARAM_READ (P#8:I)
    0x0080  LDCU.64 UR4, c[0x0][0x3d8]   <- PARAM_READ (P#10:I)
    0x0090  LDCU.64 UR12, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x00a0  UISETP.NE.U32.AND UP1, UPT, UR6, URZ, UPT
    0x00b0  ULOP3.LUT UR7, UR7, 0x7, URZ, 0xc0, !UPT
    0x00c0  SHF.L.U32 R16, R16, 0x3, RZ
    0x00d0  ULOP3.LUT UP2, URZ, UR7, 0xf, UR8, 0xf8, !UPT
    0x00e0  ULOP3.LUT UP2, URZ, URZ, URZ, URZ, 0xfc, UP2
    0x00f0  SHF.R.U32.HI R2, RZ, 0x5, R25
    0x0100  UISETP.NE.U32.AND UP0, UPT, UR5, URZ, UPT
    0x0110  UISETP.EQ.U32.AND UP2, UPT, UR4, 0x2, !UP2
    0x0120  IMAD R7, R7, 0x8, R2
    0x0130  BRA.U !UP1, 0x170   <- BRANCH (pred <- P#12:I)
    0x0140  ISETP.NE.U32.AND P0, PT, R25, RZ, PT
    0x0150  ACQBULK

## quantize_1x32_grouped_gather_sm120.cubin :: kernel_cutlass__quantize_1x32_grouped_gather_kernel_tensorptri64gmemoi641_tensorptri32gmemoi641_tensorptri32gmemoi641_tensorptri32gmemoi641__________0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/4, #5:0x44/4, #6:0x48/4, #7:0x4c/4, #8:0x50/4, #9:0x54/4, #10:0x58/4, #11:0x5c/4, #12:0x60/4
- allowed weight tensors: none; pdl param p+0x60(#12); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## silu_chunk_mul_quantize_1x32_grouped_sm120.cubin :: kernel_cutlass__silu_chunk_mul_quantize_1x32_grouped_kernel_tensorptri64gmemoi641_tensorptri32gmemoi641_tensorptri32gmemoi641_tensorptri32gmemoi641________1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/4, #5:0x44/4, #6:0x48/4, #7:0x4c/4, #8:0x50/4, #9:0x54/4, #10:0x58/4
- allowed weight tensors: none; pdl param p+0x58(#10); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (21, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  LDCU UR5, c[0x0][0x3a0]   <- PARAM_READ (P#2:T)
    0x0020  S2R R8, SR_TID.X
    0x0030  LDCU UR8, c[0x0][0x380]   <- PARAM_READ (P#0:T)
    0x0040  S2R R6, SR_CTAID.X
    0x0050  LDCU UR6, c[0x0][0x3d4]   <- PARAM_READ (P#9:I)
    0x0060  LDCU UR7, c[0x0][0x3d8]   <- PARAM_READ (P#10:I)
    0x0070  LDCU UR4, c[0x0][0x3c8]   <- PARAM_READ (P#6:I)
    0x0080  ULOP3.LUT UR5, UR5, 0x7, URZ, 0xc0, !UPT
    0x0090  LDCU UR12, c[0x0][0x370]   <- PARAM_READ (DRV:0x370)
    0x00a0  ULOP3.LUT UP0, URZ, UR5, 0xf, UR8, 0xf8, !UPT
    0x00b0  LDCU.64 UR8, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x00c0  ULOP3.LUT UP0, URZ, URZ, URZ, URZ, 0xfc, UP0
    0x00d0  SHF.R.U32.HI R3, RZ, 0x5, R8
    0x00e0  UISETP.NE.U32.OR UP1, UPT, UR6, 0x2, UP0
    0x00f0  UISETP.NE.U32.AND UP0, UPT, UR7, URZ, UPT
    0x0100  USHF.R.S32.HI UR5, URZ, 0x7, UR4
    0x0110  USHF.L.U32 UR12, UR12, 0x3, URZ
    0x0120  BRA.U !UP0, 0x160   <- BRANCH (pred <- P#10:I)
    0x0130  ISETP.NE.U32.AND P0, PT, R8, RZ, PT
    0x0140  ACQBULK

## silu_chunk_mul_quantize_1x32_grouped_sm120.cubin :: kernel_cutlass__silu_chunk_mul_quantize_1x32_grouped_kernel_tensorptri64gmemoi641_tensorptri32gmemoi641_tensorptri32gmemoi641_tensorptri32gmemoi641________0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/16, #4:0x40/4, #5:0x44/4, #6:0x48/4, #7:0x4c/4, #8:0x50/4, #9:0x54/4, #10:0x58/4
- allowed weight tensors: none; pdl param p+0x58(#10); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above

## silu_chunk_mul_quantize_1x32_sm120.cubin :: kernel_cutlass__silu_chunk_mul_quantize_1x32_kernel_tensorptri64gmemoi641_tensorptri32gmemoi641_tensorptri32gmemoi641_______1
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/4, #4:0x34/4, #5:0x38/4, #6:0x3c/4, #7:0x40/4, #8:0x44/4
- allowed weight tensors: none; pdl param p+0x44(#8); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions (19, program order, guard shown):
    0x0000  LDC R1, c[0x0][0x37c]   <- PARAM_READ (DRV:0x37c)
    0x0010  LDCU UR6, c[0x0][0x390]   <- PARAM_READ (P#1:T)
    0x0020  S2R R24, SR_TID.X
    0x0030  LDCU UR7, c[0x0][0x380]   <- PARAM_READ (P#0:T)
    0x0040  S2R R7, SR_CTAID.X
    0x0050  LDCU UR4, c[0x0][0x3c0]   <- PARAM_READ (P#7:I)
    0x0060  LDCU UR5, c[0x0][0x3c4]   <- PARAM_READ (P#8:I)
    0x0070  LDCU UR8, c[0x0][0x370]   <- PARAM_READ (DRV:0x370)
    0x0080  ULOP3.LUT UR6, UR6, 0x7, URZ, 0xc0, !UPT
    0x0090  LDCU.64 UR10, c[0x0][0x358]   <- PARAM_READ (DRV:0x358)
    0x00a0  ULOP3.LUT UP0, URZ, UR6, 0xf, UR7, 0xf8, !UPT
    0x00b0  ULOP3.LUT UP0, URZ, URZ, URZ, URZ, 0xfc, UP0
    0x00c0  UISETP.NE.U32.OR UP1, UPT, UR4, 0x2, UP0
    0x00d0  UISETP.NE.U32.AND UP0, UPT, UR5, URZ, UPT
    0x00e0  SHF.R.U32.HI R0, RZ, 0x5, R24
    0x00f0  USHF.L.U32 UR8, UR8, 0x3, URZ
    0x0100  BRA.U !UP0, 0x140   <- BRANCH (pred <- P#8:I)
    0x0110  ISETP.NE.U32.AND P0, PT, R24, RZ, PT
    0x0120  ACQBULK

## silu_chunk_mul_quantize_1x32_sm120.cubin :: kernel_cutlass__silu_chunk_mul_quantize_1x32_kernel_tensorptri64gmemoi641_tensorptri32gmemoi641_tensorptri32gmemoi641_______0
- params (ordinal: offset/size): #0:0x0/16, #1:0x10/16, #2:0x20/16, #3:0x30/4, #4:0x34/4, #5:0x38/4, #6:0x3c/4, #7:0x40/4, #8:0x44/4
- allowed weight tensors: none; pdl param p+0x44(#8); converged True; EXIT reachable before a wait: no; verdict PASS
- pre-wait instructions: identical (address and text) to the function listed just above


```

</details>
