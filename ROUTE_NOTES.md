# ROUTE_NOTES：B300（sm_100f / sm_103）dense 路由修复 R1–R7（identity 调用）

分支 `opt/b300-route`（基于 main `bdc58b3`，本地提交，未推送）。只改 `python/fish_scales_ops/_ops/dense/sm100.py`，不加 kernel、不改调优表；
AOT 产物 `libfso_kernels_sm100.so` 与 main 逐字节相同（sha256 7a796555…）。依据：已通过两轮审核的归因
`~/fso-work/rebench_b300/runs/perf/attribution_b300/ATTRIBUTION.md`（r2）和交接文档 `HANDOFF_ROUTE_IMPL.md`。

提交（按 R5→R2→R1→R3→R4→R6→R7 的顺序各一个）：ef40df3 R5、9c095ec R2、eba2bb1 R1、6e316ac R3、dac67e8 R4、6ad99c9 R6、2433b2b R7；
实测后的修正 614a2d8（R2 加“一波放得下”条件，见第 2 节说明与第 8 节）；以及本文件。

本文件的数据部分（第 4–10 节）由 `runs/perf/b300_route/make_notes.py` 从原始文件生成（`make_tables.py` → `gen/*.md`），
原始数据与脚本在 worktree 的 `runs/perf/b300_route/`（该目录被 `.gitignore` 忽略，不在提交里；pod 上的同名目录还保存着逐位比对
存下的输出张量 `pod/bits/*/*/*.pt`，体积大，没有拷回 aniya-dev）。命令记录 `commands.txt`，进度与事故记录 `PROGRESS.md`。

## 1. 代码结构（移植到 keel PR #7 `fso_v2_sm100.cc` 时照此办理）

```
_sm100_pick_dense_kernel(M, N, K, has_epi, ctx, has_res, act_code, weights_ready):
    (kname, kind, extra) = _sm100_pick_dense_kernel_base(...)    # bdc58b3 的整条规则级联，逐字未改
    if has_epi:                                                  # bias / residual / activation 任一存在
        return (kname, kind, extra)                              # epilogue 调用不受任何影响
    return _sm100_identity_route_fixes(M, N, K, sm_count, kname, kind, extra, weights_ready)
```

- 修复规则只看两样东西：级联原本选出的 kernel 名（下称“原路由”）和 (M, N, K)。所以移植时不需要改级联本身，
  在 C++ 的选路函数返回前、`!has_epi` 时加一个后处理函数即可，规则按下面第 2 节的顺序逐条判断，命中即返回。
- 新 kernel 的启动参数（`extra`）沿用级联自己的公式：peak 类是 max_active_clusters，按簇形
  c1x1 = sm_count，c2x1 = sm_count/2（148 SM 时 74），c4x1 = 33（148 SM，否则 sm_count/4），c2x2 = 32（148 SM，否则 sm_count/4）；
  sp 类是 wf_stages。
- 下游启动代码不变：`kind` 从 sp 变成 peak（R2）时，`_launch_dense_mxfp8` 会按 peak 处理——PDL 开关读
  `families.dense_mxfp8`，`pdl_peak = 2 if (weights_ready and K >= 512) else 1`（PDL 关时 0）；
  sp 的 1-SM tile（R1）启动时 `mac = sm_count`（名字里没有 `_c2x1_`）。C++ 里这两处要与 Python 一致。
- 148 SM 是 B300 的值；所有阈值都按 `sm_count` 写，其他 SM 数时公式同样适用（只在 148 SM 上测过）。

## 2. 规则的精确条件（按代码里的判断顺序；全部只对 identity 调用）

记 `t(x, y) = ceil(x / y)`，`S = sm_count`，`slots = max(1, S // 2)`（2-SM 簇槽数，148 SM 时 74），`m_cl = t(M, 256)`。

| 顺序 | 规则 | 条件（原路由 + 形状） | 新 kernel | extra |
|---:|---|---|---|---|
| 1 | R1 | 原路由 == `sm100_sp_256x64_c2x1_id` 且 128 < M ≤ 192 且 K ≤ 2560 | `sm100_sp_128x64_id`（kind sp） | wf_sp：`wf1 = 4 if (pdl and weights_ready) else 0`（pdl = `families.dense_smallm` 的 PDL 开关），`kb = K // 128`，`wf_sp = wf1 if kb >= 5 else (min(wf1, 2) if kb >= 4 else 0)` |
| 2 | R2 | 原路由 == `sm100_sp_256x64_c2x1_id` 且 256 < M ≤ 640 且 N ≤ 2048 且 K ≥ 4096 且 `t(M,256) * t(N,64) * 2 <= S`（非 swap 的 256×64 一波放得下） | `sm100_peak_256x64_c2x1_id`（kind peak） | slots |
| 3 | R3 | 原路由 == `sm100_peak_128x128_c1x1_id` 且 K ≤ 512 且 M > 256 且 `t(M,128) * t(N,128) > 2*S`；然后：若 `N % 256 == 0` 且 `t(M,128) * (N/256) <= 2*S` → 左；否则若 `K % 256 == 0` → 右；否则不改 | 左：`sm100_peak_128x256_c1x1_id`；右：`sm100_peak_256x192_k256_c2x1_id` | 左：S；右：slots |
| 4 | 护栏 | 原路由 == `sm100_peak_256x256_c2x2_st_nm_id` 且 M ≤ 2048：跳过第 5、6 行（保持原路由） | — | — |
| 5 | R5 | 原路由以 `sm100_peak_256x128_c2x1` 或 `sm100_peak_256x256_c2x1` 或 `sm100_peak_256x256_c2x2` 开头，且 N ≥ 4096，且 512 ≤ M ≤ 4096；令 `w_t = t(m_cl * t(N, t), slots)`（t = 128 / 192 / 256），要求 `w192 < w128` 且 `w192 <= w256 + 1` 且 `w192*192 <= w256*256` | `sm100_peak_256x192_c2x1_id` | slots |
| 6 | R4 | 原路由 == `sm100_peak_256x256_c2x2_st_nm_id` 且 N ≥ 4096（M ≤ 2048 已被第 4 行挡住；R5 命中的格子 R5 优先） | `sm100_peak_256x256_c2x1_st_sw1_id` | slots |
| 7 | R6 | 原路由 == `sm100_peak_256x128_c2x4_clc_nm_id` | `sm100_peak_256x192_c2x1_id` | slots |
| 8 | R7a | 原路由 == `sm100_peak_256x128_c2x1_st_sw4_id` 且 (M, N, K) == (4096, 2560, 9728) | `sm100_peak_256x128_c4x1_st_id` | 33（148 SM；否则 S/4） |
| 9 | R7b | 原路由 == `sm100_peak_256x128_c2x1_st_sw4_id` 且 (M, N, K) == (4096, 2560, 4096) | `sm100_peak_256x256_c2x2_st_nm_id` | 32（148 SM；否则 S/4） |
| 10 | R7c | 原路由 == `sm100_peak_256x128_c2x1_st_id` 且 (M, N, K) == (256, 9216, 2048) | `sm100_peak_128x128_c1x1_id` | S |
| — | 其余 | 原样返回原路由（kernel、kind、extra 都不变） | | |

几点说明（都是代码事实）：
- 所有“原路由”都是 identity 版（`_id` 后缀）。级联在 `N % 128 != 0` 时返回 128x64，不会进入以上任何一行。
- R5 的前缀匹配不含 `sm100_peak_256x128_k256_c2x1_sw4_id`（`256x128_k256` 不以 `256x128_c2x1` 开头），也不含 2x4 簇（R6 单独处理）。
- R3 的右支要求 `K % 256 == 0`：TileK 256 的 kernel 只在 K 为 256 的倍数时用（与级联里 k256 kernel 的条件一致）；
  表内 shared_down 的 K = 512。
- 第 4 行护栏对应交接文档的修正“R5 排除 wqkv4b_M2048”：exact-wave 2x2 规则要求 M ≥ 2048，所以 “c2x2 且 M ≤ 2048”
  就是 M = 2048；表里只有 wqkv 6144×2560 M=2048 落在这里。它同时挡住了 R4（不挡的话 R4 会把这一格改成 c2x1）。
- R5 的第三个不等式 `w192*192 <= w256*256` 是交接文档“最好也排除 wqkvg_M1024”的实现：它只在 `w256 <= 2` 时比原条件更严
  （`w256 = 1` 要求 `w192 = 1`；`w256 = 2` 要求 `w192 <= 2`），表内与 Issue #12 网格上被它去掉的只有 wqkv_gated 9216×2048 M=1024
  （w128/w192/w256 = 4/3/2，192 实测中性）和 Issue #12 的 qkv 5120×2048 M=1536（原型会改，本实现保持 main 路由，未实测）。
  含义：192 宽 tile 的波数 × 列宽（按波补齐后的列数）不能多于 256 宽 tile。
- R3 的门限是 “128×128 的 tile 数 > 2·S”（交接文档的修正），原型的 “> S” 在 shared_down M=2048 上回退（审核已复现）。
- R2 的最后一个条件是本任务实测后加的（提交 614a2d8）：Issue #12 roles 的 A-B-B-A 显示 wo / o 2048×4096 在 M=576 上 R2 让三个臂都慢了
  两成以上（第 8 节）。原因是 swap-AB kernel 在那里是 8×9 = 72 簇（144 个 CTA，一波），而非 swap 的 256×64 要 t(576,256)×32 = 96 簇
  （192 个 CTA，两波）。加上 “一波放得下” 之后，wo / gdn_out 只在 M = 257–512 改，conv_out / identity fc2（N=1280）在 M = 385–640 都还是一波。
  交接文档和原型都没有这个条件（原型只测了 M=512）。

## 3. 每条规则为什么原来选错了（摘自已通过审核的归因，数值见 ATTRIBUTION.md 对应小节；`:行号` 指 bdc58b3 的 `sm100.py`）

- **R5（宽 N、中大 M）**：统一选择器（`_sm100_pick_dense_kernel_base` 末尾的 74 槽代价）给每波的权重是
  256×128 = 0.50、256×192 = 0.75（K ≥ 4096 且 N%192==0 时 0.73）× N 覆盖率、256×256 = 0.85。0.75 = 0.50 × 192/128，
  等于假设 192 宽 tile 每列效率与 128 宽一样；0.85 < 0.50 × 2，等于假设 256 宽有效率红利。于是 “128 要 3 波、192 只要 2 波”
  的格子两者代价几乎相等而选了 128，多波格子 256 总是赢。官方 worker 同会话 A/B 里这些格子 256×192 最快。前面的 1-wave 规则
  （Tier 1）和 exact-wave 2x2 规则也会把这类格子送到 256×128 / 256×256，所以 R5 按“原路由”而不是按某一个分支写。
- **R2（wo / gdn_out 2048×4096 M=512 一带）**：`:187-190` 的 mid-M narrow-N long-K 规则把它交给 V2 自己的 2-SM swap-AB
  持久 kernel `Sm100SwapABPersistentGemm`。0.3.0 在同一格用 vendored FlashInfer 的 swap-AB 持久 kernel，tile、簇、grid
  与 V2 完全相同（CUPTI 两边都是 [2,1,64]），V2 的这个 kernel 本体更慢（第 6 类问题，另立任务）。非 swap 的
  `sm100_peak_256x64_c2x1`（同 grid）与 0.3.0 持平，所以先改路由。
- **R1（M = 129–192 的 1 波 swap-AB 带）**：`:181-185` 在 N%256==0 时选 2-SM 的 256×64 swap-AB；1-SM 128×64 的 CTA 数相同，
  正是 0.3.0 decode 行（FlashInfer swap-AB (128,64),(1,1)）的形式，实测更快。原注释没有给 2-SM 胜出的测量。
- **R3（超短 K = 512，shared_down M ≥ 4096）**：`:205-211` 在 K ≤ 512 时一律用 1-SM 128×128（注释：避开 2-SM 簇同步延迟），
  没有 M 上限；M=4096 有 512 个 tile（3.5 波），M=8192 有 1024 个（6.9 波）。这类格子写回主导，tile 数减半的 128×256（≤2 波）
  或 256×192 TileK 256 都回到 0.3.0。
- **R4（exact-wave 2x2，N ≥ 4096）**：`:304-315` 选 256×256 c2x2（理由：A 的 TMA 流量减半、波效率 100%），但 4-CTA 簇在 B300
  上只驻留 32 个（128 个 SM），整段 kernel 有 20 个 SM 空着；宽 N、K=2560 时多播省下的流量补不回这 13.5%。N = 2560 的
  wo / down M=8192 上 c2x2 反而最快，所以只在 N ≥ 4096 时改。
- **R6（down 2560×9728 M=2048）**：`:317-335` 的 long-K 2x4 CLC 规则（对标 nvjet 128x128 2x4）选 8-CTA 簇的 256×128 c2x4，
  只驻留 16 簇 = 128 个 SM；V2 的同簇形 kernel 比 nvjet 慢很多。256×192 c2x1 收回一部分，剩余是 kernel 本体差距（K1）。
- **R7（三个单格）**：官方 worker A/B 各一格的证据：down M=4096 用 256×128 c4x1（0.3.0 在这里是非持久的 C++ CUTLASS）；
  wo M=4096 用 256×256 c2x2（与 R4 的窄 N 例外同向）；wqkv_gated M=256 的 Tier 1 规则选 2-SM 256×128（144 CTA），
  同为 144 CTA 的 1-SM 128×128 更快。只按精确 (M, N, K) 写，不外推。

## 4. 路由差异：官方整张表 + Issue #12 roles

**路由差异（CPU，`route_diff.py`；main = bdc58b3，fix = opt/b300-route HEAD）**

- 格子来源：官方整张表（dense_A/B/C、mlp_fwd；MoE shared expert 的 1024x2048 / 2048x512 就是 dense_C 的 shared_* 行）与 Issue #12 roles（tower 角色 × TOWER_MS，LLM qkv/o 与 qkv_tp2/o_tp2 × decode+extend 网格；每个角色 identity 调用 `today`，带 epilogue 的角色另有 `epi` 调用），共 503 个 job、388 个不同的 (M, N, K, epilogue) 调用。
- 改变的 job：52 个（官方表 34，Issue #12 18）；全部是 identity 调用。其余 451 个 job 的 (kernel, kind, extra) 与 main 完全相同；PDL 开/关、weights_ready 真/假四种组合都比过，脚本检查出的问题数 = 0。

#### 1a. 官方表里改变的格子

| 步骤:角色 | N×K | M | 规则 | main kernel（extra） | fix kernel（extra） |
|---|---|---:|---|---|---|
| dense_A:wqkv | 6144×2560 | 160 | R1 | sp_256x64_c2x1（1） | sp_128x64（4） |
| dense_A:wqkv | 6144×2560 | 192 | R1 | sp_256x64_c2x1（1） | sp_128x64（4） |
| dense_A:wqkv | 6144×2560 | 1024 | R5 | peak_256x128_c2x1_st_sw4（74） | peak_256x192_c2x1（74） |
| dense_A:wqkv | 6144×2560 | 4096 | R5 | peak_256x256_c2x2_st_nm（32） | peak_256x192_c2x1（74） |
| dense_A:wqkv | 6144×2560 | 8192 | R4 | peak_256x256_c2x2_st_nm（32） | peak_256x256_c2x1_st_sw1（74） |
| dense_A:wo | 2560×4096 | 4096 | R7 | peak_256x128_c2x1_st_sw4（74） | peak_256x256_c2x2_st_nm（32） |
| dense_A:gate_up | 19456×2560 | 1024 | R5 | peak_256x256_c2x1_clc_sw4（74） | peak_256x192_c2x1（74） |
| dense_A:gate_up | 19456×2560 | 4096 | R4 | peak_256x256_c2x2_st_nm（32） | peak_256x256_c2x1_st_sw1（74） |
| dense_A:gate_up | 19456×2560 | 8192 | R4 | peak_256x256_c2x2_st_nm（32） | peak_256x256_c2x1_st_sw1（74） |
| dense_A:gate | 9728×2560 | 512 | R5 | peak_256x128_c2x1_st（74） | peak_256x192_c2x1（74） |
| dense_A:gate | 9728×2560 | 2048 | R5 | peak_256x256_c2x1_st_sw1（74） | peak_256x192_c2x1（74） |
| dense_A:gate | 9728×2560 | 8192 | R4 | peak_256x256_c2x2_st_nm（32） | peak_256x256_c2x1_st_sw1（74） |
| dense_A:down | 2560×9728 | 2048 | R6 | peak_256x128_c2x4_clc_nm（16） | peak_256x192_c2x1（74） |
| dense_A:down | 2560×9728 | 4096 | R7 | peak_256x128_c2x1_st_sw4（74） | peak_256x128_c4x1_st（33） |
| dense_B:wqkv | 5120×2048 | 160 | R1 | sp_256x64_c2x1（1） | sp_128x64（4） |
| dense_B:wqkv | 5120×2048 | 192 | R1 | sp_256x64_c2x1（1） | sp_128x64（4） |
| dense_B:wqkv | 5120×2048 | 1024 | R5 | peak_256x128_c2x1_st_sw4（74） | peak_256x192_c2x1（74） |
| dense_B:wqkv | 5120×2048 | 4096 | R5 | peak_256x256_c2x1_st_sw1（74） | peak_256x192_c2x1（74） |
| dense_B:wo | 2048×4096 | 512 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |
| dense_C:wqkv_gated | 9216×2048 | 256 | R7 | peak_256x128_c2x1_st（74） | peak_128x128_c1x1（148） |
| dense_C:wo | 2048×4096 | 512 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |
| dense_C:gdn_in_proj | 12288×2048 | 512 | R5 | peak_256x128_c2x1_st（74） | peak_256x192_c2x1（74） |
| dense_C:gdn_in_proj | 12288×2048 | 1024 | R5 | peak_256x256_c2x1_st_sw4（74） | peak_256x192_c2x1（74） |
| dense_C:gdn_in_proj | 12288×2048 | 2048 | R5 | peak_256x256_c2x1_st_sw1（74） | peak_256x192_c2x1（74） |
| dense_C:gdn_out_proj | 2048×4096 | 512 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |
| dense_C:shared_down | 2048×512 | 4096 | R3 | peak_128x128_c1x1（148） | peak_128x256_c1x1（148） |
| dense_C:shared_down | 2048×512 | 8192 | R3 | peak_128x128_c1x1（148） | peak_256x192_k256_c2x1（74） |
| dense_A:cubic | 4096×4096 | 4096 | R5 | peak_256x256_c2x2_st_nm（32） | peak_256x192_c2x1（74） |
| dense_A:cubic | 6144×6144 | 6144 | R4 | peak_256x256_c2x2_st_nm（32） | peak_256x256_c2x1_st_sw1（74） |
| mlp_fwd:gate_up | 19456×2560 | 1024 | R5 | peak_256x256_c2x1_clc_sw4（74） | peak_256x192_c2x1（74） |
| mlp_fwd:down | 2560×9728 | 2048 | R6 | peak_256x128_c2x4_clc_nm（16） | peak_256x192_c2x1（74） |
| mlp_fwd:gate_up | 19456×2560 | 4096 | R4 | peak_256x256_c2x2_st_nm（32） | peak_256x256_c2x1_st_sw1（74） |
| mlp_fwd:down | 2560×9728 | 4096 | R7 | peak_256x128_c2x1_st_sw4（74） | peak_256x128_c4x1_st（33） |
| mlp_fwd:gate_up | 19456×2560 | 8192 | R4 | peak_256x256_c2x2_st_nm（32） | peak_256x256_c2x1_st_sw1（74） |

#### 1b. Issue #12 roles 里改变的格子（全部是 identity 调用；fc1/fc2 只有 `today` 臂是 identity，生产用的 epi 臂不变）

| 族:角色 | 调用 | N×K | M | 规则 | main kernel（extra） | fix kernel（extra） |
|---|---|---|---:|---|---|---|
| tower:fc1 | today | 5120×1280 | 182 | R1 | sp_256x64_c2x1（1） | sp_128x64（4） |
| tower:fc1 | today | 5120×1280 | 1079 | R5 | peak_256x128_c2x1_st_sw4（74） | peak_256x192_c2x1（74） |
| tower:fc2 | today | 1280×5120 | 533 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |
| tower:conv_out | today | 1280×7680 | 533 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |
| llm_tp1:qkv | today | 5120×2048 | 144 | R1 | sp_256x64_c2x1（1） | sp_128x64（4） |
| llm_tp1:qkv | today | 5120×2048 | 160 | R1 | sp_256x64_c2x1（1） | sp_128x64（4） |
| llm_tp1:qkv | today | 5120×2048 | 192 | R1 | sp_256x64_c2x1（1） | sp_128x64（4） |
| llm_tp1:qkv | today | 5120×2048 | 1024 | R5 | peak_256x128_c2x1_st_sw4（74） | peak_256x192_c2x1（74） |
| llm_tp1:qkv | today | 5120×2048 | 1280 | R5 | peak_256x128_c2x1_st_sw4（74） | peak_256x192_c2x1（74） |
| llm_tp1:qkv | today | 5120×2048 | 3072 | R5 | peak_256x256_c2x1_st_sw1（74） | peak_256x192_c2x1（74） |
| llm_tp1:qkv | today | 5120×2048 | 4096 | R5 | peak_256x256_c2x1_st_sw1（74） | peak_256x192_c2x1（74） |
| llm_tp1:o | today | 2048×4096 | 288 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |
| llm_tp1:o | today | 2048×4096 | 320 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |
| llm_tp1:o | today | 2048×4096 | 352 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |
| llm_tp1:o | today | 2048×4096 | 384 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |
| llm_tp1:o | today | 2048×4096 | 416 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |
| llm_tp1:o | today | 2048×4096 | 448 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |
| llm_tp1:o | today | 2048×4096 | 512 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |

带 epilogue 的 job 36 个，改变 0 个（`problems` 检查：epilogue 调用的 kernel 一旦不同就报错）。


#### 1c. 单独列出：音频塔 conv_out（1280×7680）、identity fc2（1280×5120）、表外的 wo（2048×4096）

逐个 M 扫描（M = 1..16384，identity，weights_ready 真；假时改变集合相同，脚本已核对）：

| 形状 | 改变的 M 区间 | main kernel → fix kernel | 其中在 Issue #12 网格上的 M | 规则 |
|---|---|---|---|---|
| fc2（identity） 1280×5120 | 385–640 | sp_256x64_c2x1 → peak_256x64_c2x1 | 533 | R2 |
| conv_out 1280×7680 | 385–640 | sp_256x64_c2x1 → peak_256x64_c2x1 | 533 | R2 |
| wo / gdn_out 2048×4096 | 257–512 | sp_256x64_c2x1 → peak_256x64_c2x1 | 288, 320, 352, 384, 416, 448, 512 | R2 |

说明：conv_out / fc2 在 M = 257–384 由 Tier 0b 的 split-K（sk_128x64_s2）接住，不变；M = 385–448 不在 Tier 0b（它只到 M ≤ 384），落到 sp_256x64_c2x1，所以 R2 从 M = 385 起生效（交接文档写的 448–640 偏窄）。


#### 1d. 全部形状的扫描足迹（M = 1..16384，identity；只列改变的区间；粗体 = 官方表或 Issue #12 网格上的 M）

| N×K | 改变的 M 区间（main → fix） |
|---|---|
| 1280×5120 | 385–640 sp_256x64_c2x1→peak_256x64_c2x1（网格上：**533**） |
| 1280×7680 | 385–640 sp_256x64_c2x1→peak_256x64_c2x1（网格上：**533**） |
| 2048×512 | 2305–4736 peak_128x128_c1x1→peak_128x256_c1x1（网格上：**4096**）; 4737–16384 peak_128x128_c1x1→peak_256x192_k256_c2x1（网格上：**8192**） |
| 2048×4096 | 257–512 sp_256x64_c2x1→peak_256x64_c2x1（网格上：**288, 320, 352, 384, 416, 448, 512**） |
| 2560×4096 | 4096 peak_256x128_c2x1_st_sw4→peak_256x256_c2x2_st_nm（网格上：**4096**） |
| 2560×9728 | 2048 peak_256x128_c2x4_clc_nm→peak_256x192_c2x1（网格上：**2048**）; 2304 peak_256x128_c2x4_clc_nm→peak_256x192_c2x1; 4096 peak_256x128_c2x1_st_sw4→peak_256x128_c4x1_st（网格上：**4096**） |
| 4096×4096 | 1153–1536 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1; 2561–2816 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1; 2817–3071 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 3072 peak_256x256_c2x2_st_nm→peak_256x192_c2x1; 3073–4095 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 4096 peak_256x256_c2x2_st_nm→peak_256x192_c2x1（网格上：**4096**）; 5120 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1; 6144 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1; 7168 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1; 8192 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1 |
| 5120×1280 | 129–192 sp_256x64_c2x1→sp_128x64（网格上：**182**）; 769–1023 peak_256x128_c2x1_st→peak_256x192_c2x1; 1024–1280 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1（网格上：**1079**）; 2049–2560 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1; 2817–3072 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1; 3585–4096 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1 |
| 5120×2048 | 129–192 sp_256x64_c2x1→sp_128x64（网格上：**144, 160, 192**）; 769–1023 peak_256x128_c2x1_st→peak_256x192_c2x1; 1024–1280 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1（网格上：**1024, 1280**）; 2049–2304 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1; 2305–2560 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 2817–3328 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1（网格上：**3072**）; 3585–4096 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1（网格上：**4096**） |
| 6144×2560 | 129–192 sp_256x64_c2x1→sp_128x64（网格上：**160, 192**）; 769–1023 peak_256x128_c2x1_st→peak_256x192_c2x1; 1024 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1（网格上：**1024**）; 1537–1792 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1; 1793–2047 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 2049–2816 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 3073–3328 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 3841–4095 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 4096 peak_256x256_c2x2_st_nm→peak_256x192_c2x1（网格上：**4096**）; 6144 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1; 8192 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1（网格上：**8192**） |
| 6144×6144 | 769–1023 peak_256x128_c2x1_st→peak_256x192_c2x1; 1024 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1; 1537–1792 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1; 1793–2047 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 2049–2816 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 3073–3328 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 3841–4095 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 4096 peak_256x256_c2x2_st_nm→peak_256x192_c2x1; 6144 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1（网格上：**6144**）; 8192 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1 |
| 8192×8192 | 513–768 peak_256x128_c2x1_st→peak_256x192_c2x1; 1281–2047 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 2305–2559 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 2560 peak_256x256_c2x2_st_nm→peak_256x192_c2x1; 2817–3071 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 3072 peak_256x256_c2x2_st_nm→peak_256x192_c2x1; 3584 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1 |
| 9216×2048 | 256 peak_256x128_c2x1_st→peak_128x128_c1x1（网格上：**256**）; 513–768 peak_256x128_c2x1_st→peak_256x192_c2x1; 1025–1280 peak_256x128_c2x1_st_sw4→peak_256x192_c2x1; 1281–1792 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 2049–2304 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1 |
| 9728×2560 | 512 peak_256x128_c2x1_st→peak_256x192_c2x1（网格上：**512**）; 1025–2048 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1（网格上：**2048**）; 2305–2560 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 8192 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1（网格上：**8192**） |
| 12288×2048 | 512 peak_256x128_c2x1_st→peak_256x192_c2x1（网格上：**512**）; 769–1023 peak_256x128_c2x1_st→peak_256x192_c2x1; 1024 peak_256x256_c2x1_st_sw4→peak_256x192_c2x1（网格上：**1024**）; 1025–1280 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 1793–2048 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1（网格上：**2048**） |
| 12288×12288 | 512 peak_256x128_c2x1_st→peak_256x192_c2x1; 769–1023 peak_256x128_c2x1_st→peak_256x192_c2x1; 1024 peak_256x256_c2x1_st_sw4→peak_256x192_c2x1; 1025–1280 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 1793–2047 peak_256x256_c2x1_st_sw1→peak_256x192_c2x1; 3072 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1 |
| 16384×16384 | 513–1023 peak_256x128_c2x1_st→peak_256x192_c2x1; 1024–1536 peak_256x256_c2x1_clc_sw4→peak_256x192_c2x1; 2304 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1; 2560 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1; 2816 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1; 3072 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1; 3328 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1; 3584 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1; 3840 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1 |
| 19456×2560 | 513–1023 peak_256x128_c2x1_st→peak_256x192_c2x1; 1024–1280 peak_256x256_c2x1_clc_sw4→peak_256x192_c2x1（网格上：**1024**）; 4096 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1（网格上：**4096**）; 8192 peak_256x256_c2x2_st_nm→peak_256x256_c2x1_st_sw1（网格上：**8192**） |

网格外的 M 没有实测；规则按 m_cl = ceil(M/256) 的波数决定，网格外的点与同一 m_cl 的网格点同属一种波数结构。


## 5. 逐位比对

**逐位比对（B300；main 与 fix 各一个进程，各自保存输出，之后在第三个进程里比较）**

- 第一次（fix = 2433b2b，47 格，含 R2 下 o M=576）：PDL 开 235/235 逐位相同（SHA 235/235，输入相同 235，split-K 0）；PDL 关 SHA 相同 235/235。
- 最终树（fix = HEAD，46 格）：PDL 开 230/230 逐位相同（SHA 230/230，输入相同 230，split-K 0）；PDL 关 SHA 相同 230/230。

- 下表所用（`pod/bits/cmp_pdl_on_r2_main_vs_fix.json`）PDL 开：230 个 (格子, 调用)，路由改变 230，输入相同 230，输出 SHA-256 相同 230，逐元素 `torch.equal` 相同 230/230，涉及 split-K 0，全部有限 230，同进程重复调用逐位相同 230。
- PDL 关（`FSO_DISABLE_PDL=1`，`pod/bits/cmp_pdl_off_r2_main_vs_fix.json`，只记 SHA-256）：230 个，路由改变 230，输入相同 230，输出 SHA-256 相同 230，split-K 0。
- main 自己 PDL 开 vs 关的输出 SHA 相同：230/230。
- 五种调用：bsfp8 = compat.linear_fp8（int32 打包 scale，官方 bsfp8 列）；bsfp8_f32 = 同上但 FP32 scale（op 内 repack，weights_ready=False）；mxfp8 = compat.linear_mxfp8（官方 mxfp8 列）；dense = fso.dense.linear（Issue #12 fso_today）；bf16 = compat.linear_bf16（weights_ready=False）。输入在 CPU 上按格子种子生成，两进程相同。

| 格子 | 出处 | main 路由 → fix 路由 | kernel 类（CUPTI，GEMM）main → fix | PDL 开：逐位相同 | PDL 关：SHA 相同 |
|---|---|---|---|---:|---:|
| fc2_id_M385（1280×5120） | extra:range_end | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| fc2_id_M533（1280×5120） | tower:fc2 | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| fc2_id_M640（1280×5120） | extra:range_end | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| conv_out_M385（1280×7680） | extra:range_end | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| conv_out_M448（1280×7680） | extra:range_end | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| conv_out_M533（1280×7680） | tower:conv_out | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| conv_out_M640（1280×7680） | extra:range_end | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| sd_M4096（2048×512） | dense_C:qwen3.5-35a3:shared_down | peak_128x128_c1x1 → peak_128x256_c1x1 | Sm100PeakGemm 12812832 → Sm100PeakGemm 12825632 | 5/5 | 5/5 |
| sd_M8192（2048×512） | dense_C:qwen3.5-35a3:shared_down | peak_128x128_c1x1 → peak_256x192_k256_c2x1 | Sm100PeakGemm 12812832 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| wo2k_M257（2048×4096） | extra:range_end | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| wo2k_M288（2048×4096） | llm_tp1:o | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| wo2k_M320（2048×4096） | llm_tp1:o | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| wo2k_M352（2048×4096） | llm_tp1:o | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| wo2k_M384（2048×4096） | llm_tp1:o | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| wo2k_M416（2048×4096） | llm_tp1:o | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| wo2k_M448（2048×4096） | llm_tp1:o | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| wo2k_M512（2048×4096） | dense_B:qwen3-30a3:wo, dense_C:qwen3.5-35a3:gdn_out_proj, dense_C:qwen3.5-35a3:wo, llm_tp1:o | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
| wo4b_M4096（2560×4096） | dense_A:qwen3-4b:wo | peak_256x128_c2x1_st_sw4 → peak_256x256_c2x2_st_nm | Sm100PeakGemm 25612832 → Sm100PeakGemm 25625632 | 5/5 | 5/5 |
| dn4b_M2048（2560×9728） | dense_A:qwen3-4b:down, mlp_fwd:mlp:down | peak_256x128_c2x4_clc_nm → peak_256x192_c2x1 | Sm100PeakGemm 25612832 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| dn4b_M4096（2560×9728） | dense_A:qwen3-4b:down, mlp_fwd:mlp:down | peak_256x128_c2x1_st_sw4 → peak_256x128_c4x1_st | Sm100PeakGemm 25612832 → Sm100PeakGemm 25612832 | 5/5 | 5/5 |
| cub4096（4096×4096） | dense_A:qwen3-4b:cubic | peak_256x256_c2x2_st_nm → peak_256x192_c2x1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| fc1_id_M182（5120×1280） | tower:fc1 | sp_256x64_c2x1 → sp_128x64 | Sm100SwapABPersistentGemm 2566432 → Sm100SwapABPersistentGemm 1286432 | 5/5 | 5/5 |
| fc1_id_M1079（5120×1280） | tower:fc1 | peak_256x128_c2x1_st_sw4 → peak_256x192_c2x1 | Sm100PeakGemm 25612832 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| wqkv30_M144（5120×2048） | llm_tp1:qkv | sp_256x64_c2x1 → sp_128x64 | Sm100SwapABPersistentGemm 2566432 → Sm100SwapABPersistentGemm 1286432 | 5/5 | 5/5 |
| wqkv30_M160（5120×2048） | dense_B:qwen3-30a3:wqkv, llm_tp1:qkv | sp_256x64_c2x1 → sp_128x64 | Sm100SwapABPersistentGemm 2566432 → Sm100SwapABPersistentGemm 1286432 | 5/5 | 5/5 |
| wqkv30_M192（5120×2048） | dense_B:qwen3-30a3:wqkv, llm_tp1:qkv | sp_256x64_c2x1 → sp_128x64 | Sm100SwapABPersistentGemm 2566432 → Sm100SwapABPersistentGemm 1286432 | 5/5 | 5/5 |
| wqkv30_M1024（5120×2048） | dense_B:qwen3-30a3:wqkv, llm_tp1:qkv | peak_256x128_c2x1_st_sw4 → peak_256x192_c2x1 | Sm100PeakGemm 25612832 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| wqkv30_M1280（5120×2048） | llm_tp1:qkv | peak_256x128_c2x1_st_sw4 → peak_256x192_c2x1 | Sm100PeakGemm 25612832 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| wqkv30_M3072（5120×2048） | llm_tp1:qkv | peak_256x256_c2x1_st_sw1 → peak_256x192_c2x1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| wqkv30_M4096（5120×2048） | dense_B:qwen3-30a3:wqkv, llm_tp1:qkv | peak_256x256_c2x1_st_sw1 → peak_256x192_c2x1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| wqkv4b_M160（6144×2560） | dense_A:qwen3-4b:wqkv | sp_256x64_c2x1 → sp_128x64 | Sm100SwapABPersistentGemm 2566432 → Sm100SwapABPersistentGemm 1286432 | 5/5 | 5/5 |
| wqkv4b_M192（6144×2560） | dense_A:qwen3-4b:wqkv | sp_256x64_c2x1 → sp_128x64 | Sm100SwapABPersistentGemm 2566432 → Sm100SwapABPersistentGemm 1286432 | 5/5 | 5/5 |
| wqkv4b_M1024（6144×2560） | dense_A:qwen3-4b:wqkv | peak_256x128_c2x1_st_sw4 → peak_256x192_c2x1 | Sm100PeakGemm 25612832 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| wqkv4b_M4096（6144×2560） | dense_A:qwen3-4b:wqkv | peak_256x256_c2x2_st_nm → peak_256x192_c2x1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| wqkv4b_M8192（6144×2560） | dense_A:qwen3-4b:wqkv | peak_256x256_c2x2_st_nm → peak_256x256_c2x1_st_sw1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25625632 | 5/5 | 5/5 |
| cub6144（6144×6144） | dense_A:qwen3-4b:cubic | peak_256x256_c2x2_st_nm → peak_256x256_c2x1_st_sw1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25625632 | 5/5 | 5/5 |
| wqkvg_M256（9216×2048） | dense_C:qwen3.5-35a3:wqkv_gated | peak_256x128_c2x1_st → peak_128x128_c1x1 | Sm100PeakGemm 25612832 → Sm100PeakGemm 12812832 | 5/5 | 5/5 |
| gate4b_M512（9728×2560） | dense_A:qwen3-4b:gate | peak_256x128_c2x1_st → peak_256x192_c2x1 | Sm100PeakGemm 25612832 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| gate4b_M2048（9728×2560） | dense_A:qwen3-4b:gate | peak_256x256_c2x1_st_sw1 → peak_256x192_c2x1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| gate4b_M8192（9728×2560） | dense_A:qwen3-4b:gate | peak_256x256_c2x2_st_nm → peak_256x256_c2x1_st_sw1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25625632 | 5/5 | 5/5 |
| gdnin_M512（12288×2048） | dense_C:qwen3.5-35a3:gdn_in_proj | peak_256x128_c2x1_st → peak_256x192_c2x1 | Sm100PeakGemm 25612832 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| gdnin_M1024（12288×2048） | dense_C:qwen3.5-35a3:gdn_in_proj | peak_256x256_c2x1_st_sw4 → peak_256x192_c2x1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| gdnin_M2048（12288×2048） | dense_C:qwen3.5-35a3:gdn_in_proj | peak_256x256_c2x1_st_sw1 → peak_256x192_c2x1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| gu4b_M1024（19456×2560） | dense_A:qwen3-4b:gate_up, mlp_fwd:mlp:gate_up | peak_256x256_c2x1_clc_sw4 → peak_256x192_c2x1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25619232 | 5/5 | 5/5 |
| gu4b_M4096（19456×2560） | dense_A:qwen3-4b:gate_up, mlp_fwd:mlp:gate_up | peak_256x256_c2x2_st_nm → peak_256x256_c2x1_st_sw1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25625632 | 5/5 | 5/5 |
| gu4b_M8192（19456×2560） | dense_A:qwen3-4b:gate_up, mlp_fwd:mlp:gate_up | peak_256x256_c2x2_st_nm → peak_256x256_c2x1_st_sw1 | Sm100PeakGemm 25625632 → Sm100PeakGemm 25625632 | 5/5 | 5/5 |


## 6. 门禁、parity、tests/dense correctness

#### 门禁（`build/gates.py`，CPU；fix 与 main 各跑一次）

| 门禁 | fix（`gates_fix.log`） | main bdc58b3（`gates_main_bdc58b3.log`） |
|---|---|---|
| Gate 1: Contract Snapshot (59 schemas, 85 sigs, __all__, fakes) | PASS | PASS |
| Gate 2: Frozen 0.3.0 test_public_surface.py | PASS | PASS |
| Gate 3: Clean Import (-W error::DeprecationWarning, zero cutlass/tvm_ffi) | PASS | PASS |
| Gate 4: Tuning Table Schema & Kernel Meta Alignment | PASS | PASS |
| Gate 5: Host-Routing AST Lint | PASS | PASS |
| Gate 6: Binary Resource Usage (cuobjdump -res-usage on .cubins) | PASS | PASS |
| Gate 7: Manifest Reachability (Zero Dead / Unrouted Cubins) | FAIL | FAIL |

Gate 7 两边都失败，原因相同（`UNREACHABLE: sm_100f:repack_ue8m0_per_row_sm100`，bdc58b3 原有，见日志）；其余 6 个门禁两边都通过。


**官方 parity 与 tests/dense correctness（B300）**

| 运行 | 文件 | total | passed | failed | all_pass | PDL |
|---|---|---:|---:|---:|---|---|
| parity_fix_default | `pod/parity/parity_fix_default.json` | 198 | 198 | 0 | True | 开（fix = 2433b2b） |
| parity_fix_pdl_off | `pod/parity/parity_fix_pdl_off.json` | 198 | 198 | 0 | True | 关（V2 worker 带 FSO_DISABLE_PDL=1；fix = 2433b2b） |
| parity_main_default | `pod/parity/parity_main_default.json` | 198 | 198 | 0 | True | 开（main，参照） |
| parity_fix_default_r2 | `pod/parity/parity_fix_default_r2.json` | 198 | 198 | 0 | True | 开（fix = HEAD） |
| parity_fix_pdl_off_r2 | `pod/parity/parity_fix_pdl_off_r2.json` | 198 | 198 | 0 | True | 关（fix = HEAD） |

| pytest | 文件 | tests | failures | errors | skipped | 失败用例 |
|---|---|---:|---:|---:|---:|---|
| test_dense_correctness_fix | `pod/tests/test_dense_correctness_fix.xml` | 7 | 1 | 0 | 0 | test_dense_k0_and_sm100_linear_fp8_misaligned_residual |
| test_dense_correctness_fix_pdl_off | `pod/tests/test_dense_correctness_fix_pdl_off.xml` | 7 | 1 | 0 | 0 | test_dense_k0_and_sm100_linear_fp8_misaligned_residual |
| test_dense_correctness_main | `pod/tests/test_dense_correctness_main.xml` | 7 | 1 | 0 | 0 | test_dense_k0_and_sm100_linear_fp8_misaligned_residual |
| t85e_dense_correctness_fix | `pod/tests/t85e_dense_correctness_fix.xml` | 7 | 0 | 0 | 0 | — |
| t85e_dense_correctness_fix_pdl_off | `pod/tests/t85e_dense_correctness_fix_pdl_off.xml` | 7 | 0 | 0 | 0 | — |
| t85e_dense_correctness_main | `pod/tests/t85e_dense_correctness_main.xml` | 7 | 0 | 0 | 0 | — |
| test_dense_correctness_fix_r2 | `pod/tests/test_dense_correctness_fix_r2.xml` | 7 | 1 | 0 | 0 | test_dense_k0_and_sm100_linear_fp8_misaligned_residual |
| t85e_dense_correctness_fix_r2 | `pod/tests/t85e_dense_correctness_fix_r2.xml` | 7 | 0 | 0 | 0 | — |
| t85e_dense_correctness_fix_pdl_off_r2 | `pod/tests/t85e_dense_correctness_fix_pdl_off_r2.xml` | 7 | 0 | 0 | 0 | — |

- 名字带 `_r2` 的是最终树（HEAD）上的重跑，其余 fix 行是 2433b2b（两者只差 R2 的一波条件）。
- `test_dense_correctness_*`：本分支（= bdc58b3）自己的测试文件。`t85e_dense_correctness_*`：同一测试目录，但 `tests/dense/test_dense_correctness.py` 换成 main 在 bdc58b3 之后的纯测试提交 85e6b6c（main 5fcc850）的版本——它把 `linear_mxfp8_bf16x(K=0)` 这一例限定在 sm_120（sm_100 上该入口按契约拒绝一切调用），bdc58b3 版在 B300 上必然失败且会截断该用例后面的检查；`pod/mk_t85e.sh` 建这两个测试根（python/ 是指向被测树的符号链接）。
- 链日志 `chain_*.sub.log` 里的 `rc=` 是 `$(date)` 的返回码（写法问题），不代表子步骤结果；结果以上面的 json / junit xml 为准。


## 7. 性能：官方 run_perf A-B-B-A（0.3.0 / main / fix）

**官方 run_perf：0.3.0 / main / fix 按 A-B-B-A 交错（每个步骤 030, main, fix, fix, main, 030 六次独立运行）**

fix 臂用的是 2433b2b（R2 一波条件之前）；它与最终 HEAD 在官方表每个格子上的路由逐格相同（`route/fix_2433b2b_vs_HEAD.txt`：两者只在 Issue #12 o M=576 及网格外 wo M=513–576 不同），所以这些数据对 HEAD 同样成立。

#### 4a. 会话噪声：未改路由的格子（main 与 fix 代码相同）上 |ln(fix/main)| 的分布

| 步骤 | 列 | 未改格子数 | 中位 | 95 分位 | 最大 |
|---|---|---:|---:|---:|---:|
| dense_A | bsfp8 | 79 | 0.1% | 2.2% | 10.7% |
| dense_A | mxfp8 | 79 | 0.1% | 4.8% | 14.9% |
| dense_B | bsfp8 | 29 | 0.1% | 0.5% | 3.1% |
| dense_B | mxfp8 | 29 | 0.1% | 1.9% | 3.5% |
| dense_C | bsfp8 | 94 | 0.0% | 2.8% | 6.5% |
| dense_C | mxfp8 | 94 | 0.0% | 0.8% | 5.1% |
| mlp_fwd | bsfp8 | 13 | 0.1% | 0.3% | 0.3% |
| mlp_fwd | mxfp8 | 13 | 0.1% | 0.3% | 0.3% |

#### 4b. 改变路由的格子（比值 = 两次运行几何平均之比；归一化 = fix/main ÷ 同进程 cuBLAS smm 列的 fix/main）

| 步骤:角色 | M | 规则 | 列 | main/0.3.0 | fix/0.3.0 | fix/main | fix/main 归一化 | 格内噪声（两次运行差，main/fix） | 阈值 | 判定 |
|---|---:|---|---|---:|---:|---:|---:|---|---:|---|
| dense_A:wqkv | 160 | R1 | bsfp8 | 1.074 | 1.013 | 0.943 | 0.943 | 0.0% / 0.2% | 2.2% | 快于 main（超出噪声） |
| dense_A:wqkv | 160 | R1 | mxfp8 | 1.074 | 1.010 | 0.940 | 0.940 | 0.0% / 0.1% | 4.8% | 快于 main（超出噪声） |
| dense_A:wqkv | 192 | R1 | bsfp8 | 1.085 | 1.020 | 0.939 | 0.941 | 0.1% / 0.0% | 2.2% | 快于 main（超出噪声） |
| dense_A:wqkv | 192 | R1 | mxfp8 | 1.082 | 1.018 | 0.941 | 0.942 | 0.1% / 0.0% | 4.8% | 快于 main（超出噪声） |
| dense_A:wqkv | 1024 | R5 | bsfp8 | 1.017 | 0.938 | 0.922 | 0.921 | 0.1% / 0.0% | 2.2% | 快于 main（超出噪声） |
| dense_A:wqkv | 1024 | R5 | mxfp8 | 1.010 | 0.936 | 0.927 | 0.925 | 0.2% / 0.3% | 4.8% | 快于 main（超出噪声） |
| dense_A:wqkv | 4096 | R5 | bsfp8 | 1.034 | 0.959 | 0.928 | 0.930 | 1.3% / 1.6% | 2.2% | 快于 main（超出噪声） |
| dense_A:wqkv | 4096 | R5 | mxfp8 | 1.038 | 0.984 | 0.948 | 0.951 | 1.8% / 3.2% | 4.8% | 快于 main（超出噪声） |
| dense_A:wqkv | 8192 | R4 | bsfp8 | 1.011 | 0.981 | 0.971 | 0.981 | 0.5% / 0.1% | 2.2% | 快于 main（超出噪声） |
| dense_A:wqkv | 8192 | R4 | mxfp8 | 1.015 | 0.982 | 0.967 | 0.977 | 0.2% / 0.6% | 4.8% | 噪声内 |
| dense_A:wo | 4096 | R7 | bsfp8 | 1.069 | 1.003 | 0.938 | 0.951 | 1.8% / 2.9% | 2.9% | 快于 main（超出噪声） |
| dense_A:wo | 4096 | R7 | mxfp8 | 1.072 | 1.025 | 0.956 | 0.969 | 0.6% / 0.2% | 4.8% | 噪声内 |
| dense_A:gate_up | 1024 | R5 | bsfp8 | 1.041 | 0.995 | 0.957 | 0.960 | 0.5% / 0.3% | 2.2% | 快于 main（超出噪声） |
| dense_A:gate_up | 1024 | R5 | mxfp8 | 1.027 | 0.993 | 0.967 | 0.971 | 0.5% / 0.3% | 4.8% | 噪声内 |
| dense_A:gate_up | 4096 | R4 | bsfp8 | 1.070 | 0.983 | 0.919 | 0.909 | 0.5% / 7.9% | 7.9% | 快于 main（超出噪声） |
| dense_A:gate_up | 4096 | R4 | mxfp8 | 1.065 | 0.985 | 0.925 | 0.916 | 0.1% / 2.8% | 4.8% | 快于 main（超出噪声） |
| dense_A:gate_up | 8192 | R4 | bsfp8 | 1.066 | 0.971 | 0.911 | 0.911 | 0.2% / 0.1% | 2.2% | 快于 main（超出噪声） |
| dense_A:gate_up | 8192 | R4 | mxfp8 | 1.062 | 0.968 | 0.912 | 0.912 | 0.4% / 0.0% | 4.8% | 快于 main（超出噪声） |
| dense_A:gate | 512 | R5 | bsfp8 | 1.013 | 0.940 | 0.928 | 0.928 | 0.1% / 0.0% | 2.2% | 快于 main（超出噪声） |
| dense_A:gate | 512 | R5 | mxfp8 | 1.014 | 0.941 | 0.928 | 0.928 | 0.1% / 0.1% | 4.8% | 快于 main（超出噪声） |
| dense_A:gate | 2048 | R5 | bsfp8 | 1.201 | 0.981 | 0.817 | 0.878 | 1.2% / 8.4% | 8.4% | 快于 main（超出噪声） |
| dense_A:gate | 2048 | R5 | mxfp8 | 1.050 | 0.947 | 0.901 | 0.969 | 2.3% / 9.1% | 9.1% | 快于 main（超出噪声） |
| dense_A:gate | 8192 | R4 | bsfp8 | 1.038 | 0.989 | 0.953 | 0.956 | 0.8% / 0.5% | 2.2% | 快于 main（超出噪声） |
| dense_A:gate | 8192 | R4 | mxfp8 | 1.030 | 0.995 | 0.966 | 0.969 | 0.5% / 0.2% | 4.8% | 噪声内 |
| dense_A:down | 2048 | R6 | bsfp8 | 1.227 | 1.056 | 0.860 | 0.847 | 5.7% / 3.7% | 5.7% | 快于 main（超出噪声） |
| dense_A:down | 2048 | R6 | mxfp8 | 1.324 | 1.054 | 0.796 | 0.783 | 3.5% / 13.6% | 13.6% | 快于 main（超出噪声） |
| dense_A:down | 4096 | R7 | bsfp8 | 1.036 | 0.963 | 0.930 | 0.942 | 0.2% / 1.4% | 2.2% | 快于 main（超出噪声） |
| dense_A:down | 4096 | R7 | mxfp8 | 1.052 | 0.984 | 0.936 | 0.948 | 0.0% / 0.7% | 4.8% | 快于 main（超出噪声） |
| dense_A:cubic | 4096 | R5 | bsfp8 | 0.984 | 0.923 | 0.939 | 0.896 | 0.1% / 0.5% | 2.2% | 快于 main（超出噪声） |
| dense_A:cubic | 4096 | R5 | mxfp8 | 0.968 | 0.937 | 0.969 | 0.925 | 0.1% / 1.5% | 4.8% | 噪声内 |
| dense_A:cubic | 6144 | R4 | bsfp8 | 1.043 | 0.983 | 0.942 | 0.942 | 0.6% / 1.4% | 2.2% | 快于 main（超出噪声） |
| dense_A:cubic | 6144 | R4 | mxfp8 | 1.056 | 0.994 | 0.942 | 0.942 | 0.0% / 1.0% | 4.8% | 快于 main（超出噪声） |
| dense_B:wqkv | 160 | R1 | bsfp8 | 1.069 | 0.971 | 0.908 | 0.907 | 0.0% / 0.0% | 0.5% | 快于 main（超出噪声） |
| dense_B:wqkv | 160 | R1 | mxfp8 | 1.069 | 0.972 | 0.910 | 0.908 | 0.0% / 0.2% | 1.9% | 快于 main（超出噪声） |
| dense_B:wqkv | 192 | R1 | bsfp8 | 1.076 | 0.978 | 0.909 | 0.909 | 0.1% / 0.1% | 0.5% | 快于 main（超出噪声） |
| dense_B:wqkv | 192 | R1 | mxfp8 | 1.077 | 0.978 | 0.908 | 0.908 | 0.0% / 0.1% | 1.9% | 快于 main（超出噪声） |
| dense_B:wqkv | 1024 | R5 | bsfp8 | 1.058 | 0.959 | 0.906 | 0.906 | 0.4% / 1.1% | 1.1% | 快于 main（超出噪声） |
| dense_B:wqkv | 1024 | R5 | mxfp8 | 1.059 | 0.954 | 0.901 | 0.901 | 0.3% / 0.6% | 1.9% | 快于 main（超出噪声） |
| dense_B:wqkv | 4096 | R5 | bsfp8 | 1.083 | 0.995 | 0.919 | 0.925 | 0.3% / 1.2% | 1.2% | 快于 main（超出噪声） |
| dense_B:wqkv | 4096 | R5 | mxfp8 | 1.082 | 0.986 | 0.912 | 0.917 | 0.4% / 1.6% | 1.9% | 快于 main（超出噪声） |
| dense_B:wo | 512 | R2 | bsfp8 | 1.123 | 1.010 | 0.899 | 0.899 | 0.2% / 0.0% | 0.5% | 快于 main（超出噪声） |
| dense_B:wo | 512 | R2 | mxfp8 | 1.126 | 1.011 | 0.897 | 0.897 | 0.1% / 0.1% | 1.9% | 快于 main（超出噪声） |
| dense_C:wqkv_gated | 256 | R7 | bsfp8 | 1.017 | 1.000 | 0.983 | 0.984 | 0.1% / 0.1% | 2.8% | 噪声内 |
| dense_C:wqkv_gated | 256 | R7 | mxfp8 | 1.017 | 0.998 | 0.982 | 0.982 | 0.0% / 0.3% | 0.8% | 快于 main（超出噪声） |
| dense_C:wo | 512 | R2 | bsfp8 | 1.122 | 1.009 | 0.899 | 0.898 | 0.1% / 0.1% | 2.8% | 快于 main（超出噪声） |
| dense_C:wo | 512 | R2 | mxfp8 | 1.124 | 1.009 | 0.898 | 0.897 | 0.0% / 0.1% | 0.8% | 快于 main（超出噪声） |
| dense_C:gdn_in_proj | 512 | R5 | bsfp8 | 1.032 | 0.954 | 0.924 | 0.925 | 0.1% / 0.4% | 2.8% | 快于 main（超出噪声） |
| dense_C:gdn_in_proj | 512 | R5 | mxfp8 | 1.029 | 0.951 | 0.924 | 0.925 | 0.1% / 0.5% | 0.8% | 快于 main（超出噪声） |
| dense_C:gdn_in_proj | 1024 | R5 | bsfp8 | 1.076 | 1.011 | 0.940 | 0.939 | 5.5% / 0.8% | 5.5% | 快于 main（超出噪声） |
| dense_C:gdn_in_proj | 1024 | R5 | mxfp8 | 1.043 | 1.008 | 0.966 | 0.966 | 0.3% / 0.1% | 0.8% | 快于 main（超出噪声） |
| dense_C:gdn_in_proj | 2048 | R5 | bsfp8 | 1.138 | 1.016 | 0.893 | 0.896 | 4.3% / 9.7% | 9.7% | 快于 main（超出噪声） |
| dense_C:gdn_in_proj | 2048 | R5 | mxfp8 | 1.137 | 0.974 | 0.857 | 0.859 | 2.4% / 7.4% | 7.4% | 快于 main（超出噪声） |
| dense_C:gdn_out_proj | 512 | R2 | bsfp8 | 1.122 | 1.009 | 0.900 | 0.899 | 0.1% / 0.0% | 2.8% | 快于 main（超出噪声） |
| dense_C:gdn_out_proj | 512 | R2 | mxfp8 | 1.124 | 1.011 | 0.899 | 0.899 | 0.0% / 0.0% | 0.8% | 快于 main（超出噪声） |
| dense_C:shared_down | 4096 | R3 | bsfp8 | 1.097 | 1.004 | 0.915 | 0.915 | 0.0% / 0.0% | 2.8% | 快于 main（超出噪声） |
| dense_C:shared_down | 4096 | R3 | mxfp8 | 1.098 | 1.004 | 0.914 | 0.915 | 0.0% / 0.1% | 0.8% | 快于 main（超出噪声） |
| dense_C:shared_down | 8192 | R3 | bsfp8 | 1.083 | 1.003 | 0.926 | 0.927 | 0.0% / 0.1% | 2.8% | 快于 main（超出噪声） |
| dense_C:shared_down | 8192 | R3 | mxfp8 | 1.082 | 1.003 | 0.927 | 0.927 | 0.1% / 0.2% | 0.8% | 快于 main（超出噪声） |
| mlp_fwd:mlp | 1024 | gate_up R5 | bsfp8 | 0.903 | 0.868 | 0.962 | 0.963 | 0.0% / 0.1% | 0.3% | 快于 main（超出噪声） |
| mlp_fwd:mlp | 1024 | gate_up R5 | mxfp8 | 0.994 | 0.955 | 0.961 | 0.962 | 0.2% / 0.3% | 0.3% | 快于 main（超出噪声） |
| mlp_fwd:mlp | 2048 | down R6 | bsfp8 | 1.084 | 0.972 | 0.896 | 0.896 | 0.7% / 15.5% | 15.5% | 噪声内 |
| mlp_fwd:mlp | 2048 | down R6 | mxfp8 | 1.000 | 1.033 | 1.032 | 1.032 | 5.2% / 1.5% | 5.2% | 噪声内 |
| mlp_fwd:mlp | 4096 | down R7; gate_up R4 | bsfp8 | 0.976 | 0.925 | 0.948 | 0.947 | 0.0% / 0.2% | 0.3% | 快于 main（超出噪声） |
| mlp_fwd:mlp | 4096 | down R7; gate_up R4 | mxfp8 | 1.043 | 0.995 | 0.954 | 0.954 | 2.2% / 0.0% | 2.2% | 快于 main（超出噪声） |
| mlp_fwd:mlp | 8192 | gate_up R4 | bsfp8 | 0.983 | 0.925 | 0.941 | 0.941 | 0.0% / 0.1% | 0.3% | 快于 main（超出噪声） |
| mlp_fwd:mlp | 8192 | gate_up R4 | mxfp8 | 1.028 | 0.971 | 0.945 | 0.945 | 1.0% / 0.0% | 1.0% | 快于 main（超出噪声） |

官方四个步骤全部 496 个点（格子 × 两列）中，本会话 V2/0.3.0 > 1.02 的点数：main 94，fix 44（单会话两次运行的几何平均；不是合同的逐点判定，只用来看路由修复前后的变化）。


#### 4c. 官方运行清单（manifest）

| 运行 | 开始 | 结束 | status | fso_path | 继承外层锁 | 步骤 (exit, rows, error_rows) |
|---|---|---|---|---|---|---|
| dense_A_r1_030 | 2026-12-11T08:03:38.542Z | 2026-12-11T08:09:59.603Z | complete | /home/aniya/fish-scales-ops/python | True | [('dense_A', 0, 95, 0)] |
| dense_A_r2_main | 2026-12-11T08:10:01.741Z | 2026-12-11T08:15:08.768Z | complete | /home/aniya/fso-work/rebench_b300/python | True | [('dense_A', 0, 95, 0)] |
| dense_A_r3_fix | 2026-12-11T08:16:10.920Z | 2026-12-11T08:21:23.923Z | complete | /home/aniya/fso-work/opt_b300_route/python | True | [('dense_A', 0, 95, 0)] |
| dense_A_r4_fix | 2026-12-11T08:21:25.949Z | 2026-12-11T08:26:37.397Z | complete | /home/aniya/fso-work/opt_b300_route/python | True | [('dense_A', 0, 95, 0)] |
| dense_A_r5_main | 2026-12-11T08:27:39.471Z | 2026-12-11T08:32:50.722Z | complete | /home/aniya/fso-work/rebench_b300/python | True | [('dense_A', 0, 95, 0)] |
| dense_A_r6_030 | 2026-12-11T08:32:53.264Z | 2026-12-11T08:39:08.312Z | complete | /home/aniya/fish-scales-ops/python | True | [('dense_A', 0, 95, 0)] |
| dense_B_r1_030 | 2026-12-11T08:40:10.406Z | 2026-12-11T08:42:26.143Z | complete | /home/aniya/fish-scales-ops/python | True | [('dense_B', 0, 34, 0)] |
| dense_B_r2_main | 2026-12-11T08:42:28.101Z | 2026-12-11T08:44:18.044Z | complete | /home/aniya/fso-work/rebench_b300/python | True | [('dense_B', 0, 34, 0)] |
| dense_B_r3_fix | 2026-12-11T08:44:20.042Z | 2026-12-11T08:46:13.369Z | complete | /home/aniya/fso-work/opt_b300_route/python | True | [('dense_B', 0, 34, 0)] |
| dense_B_r4_fix | 2026-12-11T08:46:15.466Z | 2026-12-11T08:48:08.631Z | complete | /home/aniya/fso-work/opt_b300_route/python | True | [('dense_B', 0, 34, 0)] |
| dense_B_r5_main | 2026-12-11T08:48:10.642Z | 2026-12-11T08:50:01.575Z | complete | /home/aniya/fso-work/rebench_b300/python | True | [('dense_B', 0, 34, 0)] |
| dense_B_r6_030 | 2026-12-11T08:50:03.653Z | 2026-12-11T08:52:22.814Z | complete | /home/aniya/fish-scales-ops/python | True | [('dense_B', 0, 34, 0)] |
| dense_C_r1_030 | 2026-12-11T09:29:30.695Z | 2026-12-11T09:36:26.577Z | complete | /home/aniya/fish-scales-ops/python | True | [('dense_C', 0, 102, 0)] |
| dense_C_r2_main | 2026-12-11T09:36:28.491Z | 2026-12-11T09:42:05.110Z | complete | /home/aniya/fso-work/rebench_b300/python | True | [('dense_C', 0, 102, 0)] |
| dense_C_r3_fix | 2026-12-11T09:43:07.206Z | 2026-12-11T09:48:59.475Z | complete | /home/aniya/fso-work/opt_b300_route/python | True | [('dense_C', 0, 102, 0)] |
| dense_C_r4_fix | 2026-12-11T09:49:01.397Z | 2026-12-11T09:54:49.607Z | complete | /home/aniya/fso-work/opt_b300_route/python | True | [('dense_C', 0, 102, 0)] |
| dense_C_r5_main | 2026-12-11T09:55:51.541Z | 2026-12-11T10:01:31.190Z | complete | /home/aniya/fso-work/rebench_b300/python | True | [('dense_C', 0, 102, 0)] |
| dense_C_r6_030 | 2026-12-11T10:01:33.233Z | 2026-12-11T10:08:31.323Z | complete | /home/aniya/fish-scales-ops/python | True | [('dense_C', 0, 102, 0)] |
| mlp_fwd_r1_030 | 2026-12-11T08:53:24.901Z | 2026-12-11T08:56:03.054Z | complete | /home/aniya/fish-scales-ops/python | True | [('mlp_fwd', 0, 17, 0)] |
| mlp_fwd_r2_main | 2026-12-11T08:56:05.091Z | 2026-12-11T08:58:26.665Z | complete | /home/aniya/fso-work/rebench_b300/python | True | [('mlp_fwd', 0, 17, 0)] |
| mlp_fwd_r3_fix | 2026-12-11T08:58:28.747Z | 2026-12-11T09:00:52.496Z | complete | /home/aniya/fso-work/opt_b300_route/python | True | [('mlp_fwd', 0, 17, 0)] |
| mlp_fwd_r4_fix | 2026-12-11T09:00:54.562Z | 2026-12-11T09:03:22.761Z | complete | /home/aniya/fso-work/opt_b300_route/python | True | [('mlp_fwd', 0, 17, 0)] |
| mlp_fwd_r5_main | 2026-12-11T09:03:24.737Z | 2026-12-11T09:05:52.694Z | complete | /home/aniya/fso-work/rebench_b300/python | True | [('mlp_fwd', 0, 17, 0)] |
| mlp_fwd_r6_030 | 2026-12-11T09:05:54.742Z | 2026-12-11T09:08:38.482Z | complete | /home/aniya/fish-scales-ops/python | True | [('mlp_fwd', 0, 17, 0)] |


## 8. 性能：Issue #12 roles（含音频塔 conv_out）

**Issue #12 roles bench（官方 `bench_issue12_dense.py --run --roles conv_out,fc1,fc2,qkv,o --llm-tp 1`）**

identity 角色（conv_out、qkv、o）的 fso_today / fso_epi / fso_epi_2b 都是 identity 调用；fc1 / fc2 只有 fso_today 是 identity，fso_epi / fso_epi_2b 带 epilogue（路由不变，作对照）。比值 = 同臂两次运行几何平均之比；bf16 列（cuBLAS）是同进程漂移对照。

#### 5a. 第一组：0.3.0 / main / fix 按 030, main, fix, fix, main, 030（fix = 2433b2b，R2 还没有一波条件；`pod/i12/r*.jsonl`）

| 角色 | M | 路由改变的调用 | 臂 | main/0.3.0 | fix/0.3.0 | fix/main | 两次运行差 main / fix | cuBLAS bf16 fix/main | 判定 |
|---|---:|---|---|---:|---:|---:|---|---:|---|
| conv_out | 533 | today | fso_today | 1.198 | 1.099 | 0.917 | 0.1% / 0.0% | 1.001 | 噪声内 |
| conv_out | 533 | today | fso_epi | 1.207 | 1.084 | 0.898 | 0.2% / 0.8% | 1.001 | 快于 main（超出噪声） |
| conv_out | 533 | today | fso_epi_2b | 1.218 | 1.050 | 0.862 | 0.1% / 0.4% | 1.001 | 快于 main（超出噪声） |
| fc1 | 182 | today | fso_today | 1.034 | 1.005 | 0.972 | 0.0% / 0.0% | 1.002 | 噪声内 |
| fc1 | 182 | today | fso_epi | 0.922 | 0.919 | 0.997 | 0.1% / 0.0% | 1.002 | 对照（路由不变） |
| fc1 | 182 | today | fso_epi_2b | 0.866 | 0.868 | 1.002 | 0.0% / 0.1% | 1.002 | 对照（路由不变） |
| fc1 | 1079 | today | fso_today | 0.996 | 0.980 | 0.984 | 0.1% / 0.0% | 1.001 | 噪声内 |
| fc1 | 1079 | today | fso_epi | 0.906 | 0.906 | 1.000 | 0.1% / 0.0% | 1.001 | 对照（路由不变） |
| fc1 | 1079 | today | fso_epi_2b | 0.906 | 0.907 | 1.000 | 0.0% / 0.0% | 1.001 | 对照（路由不变） |
| fc2 | 533 | today | fso_today | 1.070 | 1.010 | 0.944 | 0.1% / 0.0% | 1.000 | 噪声内 |
| fc2 | 533 | today | fso_epi | 1.116 | 1.082 | 0.969 | 0.1% / 0.1% | 1.000 | 对照（路由不变） |
| fc2 | 533 | today | fso_epi_2b | 1.182 | 1.183 | 1.000 | 0.1% / 0.0% | 1.000 | 对照（路由不变） |
| o | 288 | today | fso_today | 1.090 | 1.022 | 0.938 | 0.2% / 0.0% | 1.000 | 噪声内 |
| o | 288 | today | fso_epi | 1.093 | 1.022 | 0.935 | 0.1% / 0.2% | 1.000 | 噪声内 |
| o | 288 | today | fso_epi_2b | 1.140 | 1.014 | 0.890 | 0.1% / 0.1% | 1.000 | 快于 main（超出噪声） |
| o | 320 | today | fso_today | 1.054 | 1.012 | 0.960 | 0.1% / 0.1% | 1.000 | 噪声内 |
| o | 320 | today | fso_epi | 1.056 | 1.013 | 0.959 | 0.5% / 0.0% | 1.000 | 噪声内 |
| o | 320 | today | fso_epi_2b | 1.146 | 1.017 | 0.888 | 0.0% / 0.0% | 1.000 | 快于 main（超出噪声） |
| o | 352 | today | fso_today | 1.051 | 0.977 | 0.929 | 0.1% / 0.1% | 1.000 | 噪声内 |
| o | 352 | today | fso_epi | 1.045 | 0.977 | 0.935 | 0.0% / 0.0% | 1.000 | 噪声内 |
| o | 352 | today | fso_epi_2b | 1.123 | 1.009 | 0.898 | 0.1% / 0.1% | 1.000 | 快于 main（超出噪声） |
| o | 384 | today | fso_today | 1.031 | 0.970 | 0.940 | 0.5% / 0.0% | 0.999 | 噪声内 |
| o | 384 | today | fso_epi | 1.028 | 0.971 | 0.945 | 0.1% / 0.1% | 0.999 | 噪声内 |
| o | 384 | today | fso_epi_2b | 1.126 | 1.015 | 0.902 | 0.0% / 0.1% | 0.999 | 快于 main（超出噪声） |
| o | 416 | today | fso_today | 1.088 | 0.985 | 0.905 | 0.0% / 0.0% | 1.001 | 快于 main（超出噪声） |
| o | 416 | today | fso_epi | 1.086 | 0.988 | 0.910 | 0.1% / 0.0% | 1.001 | 快于 main（超出噪声） |
| o | 416 | today | fso_epi_2b | 1.120 | 1.012 | 0.903 | 0.0% / 0.0% | 1.001 | 快于 main（超出噪声） |
| o | 448 | today | fso_today | 1.086 | 0.973 | 0.896 | 0.2% / 0.0% | 0.998 | 快于 main（超出噪声） |
| o | 448 | today | fso_epi | 1.083 | 0.973 | 0.898 | 0.0% / 0.1% | 0.998 | 快于 main（超出噪声） |
| o | 448 | today | fso_epi_2b | 1.123 | 1.014 | 0.903 | 0.0% / 0.0% | 0.998 | 快于 main（超出噪声） |
| o | 512 | today | fso_today | 1.102 | 0.971 | 0.881 | 0.0% / 0.1% | 1.000 | 快于 main（超出噪声） |
| o | 512 | today | fso_epi | 1.098 | 0.971 | 0.884 | 0.0% / 0.1% | 1.000 | 快于 main（超出噪声） |
| o | 512 | today | fso_epi_2b | 1.122 | 1.008 | 0.898 | 0.1% / 0.0% | 1.000 | 快于 main（超出噪声） |
| o | 576 | today | fso_today | 1.090 | 1.336 | 1.225 | 0.0% / 0.1% | 0.998 | 慢于 main（超出噪声） |
| o | 576 | today | fso_epi | 1.095 | 1.330 | 1.214 | 0.8% / 0.0% | 0.998 | 慢于 main（超出噪声） |
| o | 576 | today | fso_epi_2b | 1.137 | 1.510 | 1.327 | 1.0% / 0.0% | 0.998 | 慢于 main（超出噪声） |
| qkv | 144 | today | fso_today | 1.043 | 1.009 | 0.967 | 0.0% / 0.0% | 0.999 | 噪声内 |
| qkv | 144 | today | fso_epi | 1.044 | 1.009 | 0.967 | 0.1% / 0.1% | 0.999 | 噪声内 |
| qkv | 144 | today | fso_epi_2b | 1.063 | 0.968 | 0.911 | 0.1% / 0.1% | 0.999 | 快于 main（超出噪声） |
| qkv | 160 | today | fso_today | 1.037 | 1.003 | 0.967 | 0.0% / 0.1% | 1.000 | 噪声内 |
| qkv | 160 | today | fso_epi | 1.040 | 1.005 | 0.966 | 0.1% / 0.0% | 1.000 | 噪声内 |
| qkv | 160 | today | fso_epi_2b | 1.067 | 0.970 | 0.908 | 0.1% / 0.0% | 1.000 | 快于 main（超出噪声） |
| qkv | 192 | today | fso_today | 1.041 | 0.996 | 0.957 | 0.0% / 0.0% | 1.001 | 噪声内 |
| qkv | 192 | today | fso_epi | 1.039 | 0.996 | 0.959 | 0.0% / 0.1% | 1.001 | 噪声内 |
| qkv | 192 | today | fso_epi_2b | 1.071 | 0.971 | 0.907 | 0.0% / 0.2% | 1.001 | 快于 main（超出噪声） |
| qkv | 1024 | today | fso_today | 1.047 | 1.005 | 0.959 | 9.1% / 2.5% | 0.990 | 噪声内 |
| qkv | 1024 | today | fso_epi | 1.048 | 1.044 | 0.996 | 3.9% / 5.3% | 0.990 | 噪声内 |
| qkv | 1024 | today | fso_epi_2b | 1.115 | 1.017 | 0.912 | 1.5% / 2.1% | 0.990 | 快于 main（超出噪声） |
| qkv | 1280 | today | fso_today | 0.962 | 0.941 | 0.978 | 8.1% / 4.5% | 0.995 | 噪声内 |
| qkv | 1280 | today | fso_epi | 0.999 | 0.968 | 0.969 | 0.3% / 1.7% | 0.995 | 噪声内 |
| qkv | 1280 | today | fso_epi_2b | 1.129 | 1.009 | 0.893 | 0.9% / 1.5% | 0.995 | 快于 main（超出噪声） |
| qkv | 3072 | today | fso_today | 0.972 | 0.948 | 0.975 | 2.0% / 0.4% | 1.063 | 噪声内 |
| qkv | 3072 | today | fso_epi | 1.010 | 0.999 | 0.989 | 0.0% / 0.6% | 1.063 | 噪声内 |
| qkv | 3072 | today | fso_epi_2b | 1.093 | 1.047 | 0.958 | 0.3% / 0.5% | 1.063 | 噪声内 |
| qkv | 4096 | today | fso_today | 1.020 | 0.950 | 0.932 | 0.3% / 0.5% | 1.078 | 噪声内 |
| qkv | 4096 | today | fso_epi | 1.031 | 0.995 | 0.965 | 0.3% / 0.0% | 1.078 | 噪声内 |
| qkv | 4096 | today | fso_epi_2b | 1.068 | 0.998 | 0.935 | 0.8% / 0.6% | 1.078 | 噪声内 |

会话噪声：本组运行中路由不变的 (角色, M, 臂) 共 135 个，|ln(fix/main)| 的 95 分位 = 9.4%，最大 = 15.6%；阈值 = max(95 分位, 该格两次运行差)。

#### 5b. 第二组：最终树（HEAD，含 R2 的一波条件）main / fix 按 main, fix, fix, main（`pod/i12/p*.jsonl`）

| 角色 | M | 路由改变的调用 | 臂 | fix/main | 两次运行差 main / fix | cuBLAS bf16 fix/main | 判定 |
|---|---:|---|---|---:|---|---:|---|
| conv_out | 533 | today | fso_today | 0.918 | 0.6% / 0.2% | 0.999 | 噪声内 |
| conv_out | 533 | today | fso_epi | 0.898 | 0.1% / 0.5% | 0.999 | 快于 main（超出噪声） |
| conv_out | 533 | today | fso_epi_2b | 0.865 | 0.3% / 0.8% | 0.999 | 快于 main（超出噪声） |
| fc1 | 182 | today | fso_today | 0.972 | 0.1% / 0.0% | 1.000 | 噪声内 |
| fc1 | 182 | today | fso_epi | 0.997 | 0.1% / 0.1% | 1.000 | 对照（路由不变） |
| fc1 | 182 | today | fso_epi_2b | 1.002 | 0.0% / 0.1% | 1.000 | 对照（路由不变） |
| fc1 | 1079 | today | fso_today | 0.984 | 0.0% / 0.0% | 1.000 | 噪声内 |
| fc1 | 1079 | today | fso_epi | 1.001 | 0.1% / 0.1% | 1.000 | 对照（路由不变） |
| fc1 | 1079 | today | fso_epi_2b | 1.000 | 0.0% / 0.0% | 1.000 | 对照（路由不变） |
| fc2 | 533 | today | fso_today | 0.945 | 0.0% / 0.0% | 0.999 | 噪声内 |
| fc2 | 533 | today | fso_epi | 0.970 | 0.0% / 0.1% | 0.999 | 对照（路由不变） |
| fc2 | 533 | today | fso_epi_2b | 1.000 | 0.0% / 0.0% | 0.999 | 对照（路由不变） |
| o | 288 | today | fso_today | 0.940 | 0.3% / 0.2% | 1.000 | 噪声内 |
| o | 288 | today | fso_epi | 0.935 | 0.3% / 0.0% | 1.000 | 噪声内 |
| o | 288 | today | fso_epi_2b | 0.891 | 0.1% / 0.0% | 1.000 | 快于 main（超出噪声） |
| o | 320 | today | fso_today | 0.959 | 0.4% / 0.1% | 1.000 | 噪声内 |
| o | 320 | today | fso_epi | 0.965 | 0.5% / 0.1% | 1.000 | 噪声内 |
| o | 320 | today | fso_epi_2b | 0.888 | 0.1% / 0.1% | 1.000 | 快于 main（超出噪声） |
| o | 352 | today | fso_today | 0.928 | 0.2% / 0.1% | 0.999 | 噪声内 |
| o | 352 | today | fso_epi | 0.933 | 0.5% / 0.1% | 0.999 | 噪声内 |
| o | 352 | today | fso_epi_2b | 0.898 | 0.1% / 0.1% | 0.999 | 快于 main（超出噪声） |
| o | 384 | today | fso_today | 0.941 | 0.3% / 0.1% | 0.999 | 噪声内 |
| o | 384 | today | fso_epi | 0.942 | 0.1% / 0.2% | 0.999 | 噪声内 |
| o | 384 | today | fso_epi_2b | 0.901 | 0.0% / 0.1% | 0.999 | 快于 main（超出噪声） |
| o | 416 | today | fso_today | 0.906 | 0.0% / 0.1% | 0.999 | 快于 main（超出噪声） |
| o | 416 | today | fso_epi | 0.909 | 0.0% / 0.1% | 0.999 | 快于 main（超出噪声） |
| o | 416 | today | fso_epi_2b | 0.904 | 0.0% / 0.0% | 0.999 | 快于 main（超出噪声） |
| o | 448 | today | fso_today | 0.897 | 0.1% / 0.2% | 1.001 | 快于 main（超出噪声） |
| o | 448 | today | fso_epi | 0.898 | 0.2% / 0.1% | 1.001 | 快于 main（超出噪声） |
| o | 448 | today | fso_epi_2b | 0.904 | 0.0% / 0.1% | 1.001 | 快于 main（超出噪声） |
| o | 512 | today | fso_today | 0.882 | 0.1% / 0.0% | 1.001 | 快于 main（超出噪声） |
| o | 512 | today | fso_epi | 0.884 | 0.0% / 0.3% | 1.001 | 快于 main（超出噪声） |
| o | 512 | today | fso_epi_2b | 0.899 | 0.1% / 0.1% | 1.001 | 快于 main（超出噪声） |
| qkv | 144 | today | fso_today | 0.967 | 0.1% / 0.1% | 1.001 | 噪声内 |
| qkv | 144 | today | fso_epi | 0.968 | 0.0% / 0.1% | 1.001 | 噪声内 |
| qkv | 144 | today | fso_epi_2b | 0.913 | 0.2% / 0.0% | 1.001 | 快于 main（超出噪声） |
| qkv | 160 | today | fso_today | 0.967 | 0.0% / 0.1% | 0.999 | 噪声内 |
| qkv | 160 | today | fso_epi | 0.966 | 0.1% / 0.1% | 0.999 | 噪声内 |
| qkv | 160 | today | fso_epi_2b | 0.908 | 0.1% / 0.1% | 0.999 | 快于 main（超出噪声） |
| qkv | 192 | today | fso_today | 0.957 | 0.0% / 0.0% | 1.003 | 噪声内 |
| qkv | 192 | today | fso_epi | 0.959 | 0.1% / 0.0% | 1.003 | 噪声内 |
| qkv | 192 | today | fso_epi_2b | 0.906 | 0.1% / 0.1% | 1.003 | 快于 main（超出噪声） |
| qkv | 1024 | today | fso_today | 0.940 | 1.9% / 6.8% | 1.000 | 噪声内 |
| qkv | 1024 | today | fso_epi | 0.938 | 0.3% / 0.9% | 1.000 | 噪声内 |
| qkv | 1024 | today | fso_epi_2b | 0.904 | 1.3% / 2.0% | 1.000 | 快于 main（超出噪声） |
| qkv | 1280 | today | fso_today | 0.991 | 1.0% / 6.0% | 1.010 | 噪声内 |
| qkv | 1280 | today | fso_epi | 0.986 | 2.7% / 1.1% | 1.010 | 噪声内 |
| qkv | 1280 | today | fso_epi_2b | 0.922 | 0.0% / 1.7% | 1.010 | 噪声内 |
| qkv | 3072 | today | fso_today | 0.970 | 0.4% / 1.8% | 1.065 | 噪声内 |
| qkv | 3072 | today | fso_epi | 0.988 | 0.1% / 0.1% | 1.065 | 噪声内 |
| qkv | 3072 | today | fso_epi_2b | 0.961 | 0.0% / 0.3% | 1.065 | 噪声内 |
| qkv | 4096 | today | fso_today | 0.922 | 2.2% / 0.6% | 1.045 | 噪声内 |
| qkv | 4096 | today | fso_epi | 0.967 | 0.6% / 0.1% | 1.045 | 噪声内 |
| qkv | 4096 | today | fso_epi_2b | 0.922 | 0.6% / 0.0% | 1.045 | 噪声内 |

会话噪声：本组运行中路由不变的 (角色, M, 臂) 共 138 个，|ln(fix/main)| 的 95 分位 = 9.4%，最大 = 15.5%；阈值 = max(95 分位, 该格两次运行差)。

o M=576（R2 回退格）在两组里的 fix/main（第一组 fix = 2433b2b 走 peak_256x64_c2x1；第二组 fix = HEAD 已回到 main 路由）：

| 臂 | 第一组 fix/main | 第二组 fix/main |
|---|---:|---:|
| fso_today | 1.225 | 1.005 |
| fso_epi | 1.214 | 1.008 |
| fso_epi_2b | 1.327 | 1.005 |

说明：两组之间只有 o M=576 的 fix 路由不同（2433b2b 改成 peak_256x64_c2x1，HEAD 回到 main 的 sp_256x64_c2x1，`route/fix_2433b2b_vs_HEAD.txt`）；对 0.3.0 的比值看 5a（其余格子两棵 fix 树路由相同）。


## 9. 性能：补测（M ≥ 2048 计算型格子每臂 3 进程 × 2 批，cuBLAS 漂移归一化；其余改动格子与 MLP 块）

**补测：官方 worker 同会话交错（每格 030;main;fix;fix;main;030;030;main;fix = 每臂 3 个进程；批次 S1、S2）**

比值 = 该批该臂各进程中位数之比；归一化 = fix/main ÷ 同进程 cuBLAS 列（GEMM：smm_mxfp8；MLP：smm）的 fix/main；多批取几何平均。进程极差 = 该批该臂进程间 (max/min − 1) 的最大值。预期 = ATTRIBUTION r2 §3 末表（R7 格子取 R7 表的 P2 行）的规则/V2、规则/0.3.0。fix 臂 = 2433b2b，与 HEAD 在这些格子上路由逐格相同（同上）。

| 格子 | 批次 | fix 的 GEMM kernel（CUPTI grid） | main/0.3.0 bs / mx | fix/0.3.0 bs / mx | fix/main bs / mx | 归一化 fix/main bs / mx | 进程极差（最大） | 预期 规则/V2 bs / mx | 预期 规则/0.3.0 bs / mx | 判定 |
|---|---|---|---|---|---|---|---:|---|---|---|
| cub4096 | S1a1,S2a1 | Sm100PeakGemm [2, 1, 74] | 0.982 / 0.994 | 0.934 / 0.956 | 0.951 / 0.961 | 0.952 / 0.962 | 5.9% | 0.937 / 0.912 | 0.931 / 0.909 | 达到预期 |
| dn4b_M2048 | S1a1,S2a1 | Sm100PeakGemm [2, 1, 74] | 1.277 / 1.282 | 1.096 / 1.106 | 0.858 / 0.863 | 0.830 / 0.835 | 16.8% | 0.901 / 0.876（归因标噪声） | 1.128 / 1.088 | 达到预期 |
| dn4b_M4096 | S1a1,S2a1 | Sm100PeakGemm [4, 1, 33] | 1.039 / 1.033 | 0.987 / 0.974 | 0.951 / 0.942 | 0.958 / 0.950 | 3.3% | 0.939 / 0.957 | 0.967 / 1.007 | 达到预期 |
| sd_M4096 | S1a1,S2a1 | Sm100PeakGemm [1, 1, 148] | 1.098 / 1.096 | 1.004 / 1.003 | 0.914 / 0.915 | 0.914 / 0.915 | 0.2% | 0.913 / 0.914 | 1.004 / 1.003 | 达到预期 |
| sd_M8192 | S1a1,S2a1 | Sm100PeakGemm [2, 1, 74] | 1.081 / 1.081 | 1.002 / 1.002 | 0.927 / 0.927 | 0.927 / 0.927 | 0.3% | 0.927 / 0.927 | 1.000 / 1.002 | 达到预期 |
| wo4b_M4096 | S1a1,S2a1 | Sm100PeakGemm [2, 2, 32] | 1.074 / 1.055 | 1.013 / 1.021 | 0.943 / 0.968 | 0.933 / 0.957 | 5.2% | 0.945 / 0.952 | 1.018 / 1.000 | 达到预期 |
| wqkv30_M3072 | S1a1,S2a1 | Sm100PeakGemm [2, 1, 74] | 1.063 / 1.088 | 1.036 / 1.052 | 0.975 / 0.967 | 0.970 / 0.963 | 12.1% | — | — | （无预期值） |
| wqkv30_M4096 | S1a1,S2a1 | Sm100PeakGemm [2, 1, 74] | 1.077 / 1.069 | 0.999 / 0.994 | 0.928 / 0.930 | 0.933 / 0.935 | 9.6% | 0.919 / 0.911 | 0.990 / 0.977 | 达到预期 |
| cub6144 | S1a2,S2a2 | Sm100PeakGemm [2, 1, 74] | 1.048 / 1.055 | 1.002 / 0.998 | 0.956 / 0.946 | 0.957 / 0.946 | 2.4% | 0.950 / 0.939 | 0.987 / 0.989 | 达到预期 |
| gate4b_M2048 | S1a2,S2a2 | Sm100PeakGemm [2, 1, 74] | 1.132 / 1.134 | 0.984 / 0.956 | 0.869 / 0.843 | 0.873 / 0.848 | 12.2% | 0.971 / 0.858（归因标噪声） | 0.985 / 0.988 | 达到预期 |
| gate4b_M8192 | S1a2,S2a2 | Sm100PeakGemm [2, 1, 74] | 1.042 / 1.042 | 0.997 / 0.991 | 0.958 / 0.951 | 0.957 / 0.950 | 2.5% | 0.961 / 0.955 | 0.998 / 0.995 | 达到预期 |
| gdnin_M2048 | S1a2,S2a2 | Sm100PeakGemm [2, 1, 74] | 1.091 / 1.126 | 1.026 / 0.961 | 0.940 / 0.854 | 0.955 / 0.868 | 23.3% | 0.930 / 0.881（归因标噪声） | 1.022 / 0.988 | 达到预期 |
| gu4b_M4096 | S1a2,S2a2 | Sm100PeakGemm [2, 1, 74] | 1.075 / 1.090 | 0.996 / 1.013 | 0.927 / 0.930 | 0.928 / 0.931 | 7.7% | 0.931 / 0.945（归因标噪声） | 1.001 / 1.040 | 达到预期 |
| gu4b_M8192 | S1a2,S2a2 | Sm100PeakGemm [2, 1, 74] | 1.064 / 1.063 | 0.972 / 0.969 | 0.913 / 0.911 | 0.913 / 0.911 | 0.4% | 0.914 / 0.911 | 0.972 / 0.968 | 达到预期 |
| wqkv4b_M4096 | S1a2,S2a2 | Sm100PeakGemm [2, 1, 74] | 1.053 / 1.045 | 0.969 / 0.978 | 0.921 / 0.936 | 0.921 / 0.937 | 8.6% | 0.852 / 0.949（归因标噪声） | 0.894 / 0.960 | 达到预期 |
| wqkv4b_M8192 | S1a2,S2a2 | Sm100PeakGemm [2, 1, 74] | 1.012 / 1.020 | 0.984 / 0.983 | 0.972 / 0.964 | 0.976 / 0.968 | 0.9% | 0.970 / 0.965 | 0.986 / 0.981 | 达到预期 |
| gate4b_M512 | S1b | Sm100PeakGemm [2, 1, 74] | 1.013 / 1.014 | 0.940 / 0.936 | 0.928 / 0.923 | 0.928 / 0.923 | 0.3% | 0.927 / 0.922 | 0.939 / 0.937 | 达到预期 |
| gdnin_M1024 | S1b | Sm100PeakGemm [2, 1, 74] | 1.049 / 1.047 | 1.007 / 1.008 | 0.960 / 0.963 | 0.962 / 0.966 | 0.8% | 0.968 / 0.964 | 1.014 / 1.012 | 达到预期 |
| gdnin_M512 | S1b | Sm100PeakGemm [2, 1, 74] | 1.030 / 1.034 | 0.954 / 0.956 | 0.926 / 0.924 | 0.925 / 0.923 | 0.3% | 0.928 / 0.923 | 0.953 / 0.953 | 达到预期 |
| gu4b_M1024 | S1b | Sm100PeakGemm [2, 1, 74] | 1.032 / 1.028 | 1.002 / 0.996 | 0.970 / 0.969 | 0.970 / 0.969 | 1.1% | 0.961 / 0.964 | 0.996 / 1.001 | 达到预期 |
| wo2k_M512 | S1b | Sm100PeakGemm [2, 1, 64] | 1.122 / 1.115 | 1.009 / 1.002 | 0.899 / 0.899 | 0.900 / 0.899 | 0.3% | 0.900 / 0.898 | 1.010 / 1.003 | 达到预期 |
| wqkv30_M1024 | S1b | Sm100PeakGemm [2, 1, 74] | 1.056 / 1.061 | 0.959 / 0.955 | 0.908 / 0.900 | 0.906 / 0.898 | 1.2% | 0.903 / 0.902 | 0.957 / 0.953 | 达到预期 |
| wqkv30_M160 | S1b | Sm100SwapABPersistentGemm [1, 1, 120] | 1.068 / 1.042 | 0.970 / 0.951 | 0.908 / 0.913 | 0.909 / 0.913 | 0.2% | 0.908 / 0.913 | 0.970 / 0.953 | 达到预期 |
| wqkv30_M192 | S1b | Sm100SwapABPersistentGemm [1, 1, 120] | 1.074 / 1.054 | 0.977 / 0.956 | 0.910 / 0.907 | 0.909 / 0.907 | 0.2% | 0.909 / 0.908 | 0.976 / 0.955 | 达到预期 |
| wqkv4b_M1024 | S1b | Sm100PeakGemm [2, 1, 74] | 1.011 / 1.017 | 0.936 / 0.940 | 0.925 / 0.924 | 0.922 / 0.921 | 0.5% | 0.924 / 0.926 | 0.938 / 0.939 | 达到预期 |
| wqkv4b_M160 | S1b | Sm100SwapABPersistentGemm [1, 1, 144] | 1.075 / 1.062 | 1.014 / 0.999 | 0.943 / 0.941 | 0.945 / 0.942 | 0.2% | 0.943 / 0.942 | 1.014 / 1.000 | 达到预期 |
| wqkv4b_M192 | S1b | Sm100SwapABPersistentGemm [1, 1, 144] | 1.085 / 1.064 | 1.020 / 1.000 | 0.940 / 0.940 | 0.941 / 0.941 | 0.1% | 0.940 / 0.940 | 1.019 / 1.002 | 达到预期 |
| wqkvg_M256 | S1b | Sm100PeakGemm [1, 1, 144] | 1.015 / 1.024 | 0.997 / 1.004 | 0.982 / 0.980 | 0.984 / 0.982 | 0.3% | 0.982 / 0.981 | 0.996 / 1.006 | 达到预期 |
| mlp_M1024 | S1c,S2c | — | 0.907 / 1.000 | 0.879 / 0.968 | 0.969 / 0.968 | 0.969 / 0.968 | 5.9% | — | — | （无预期值） |
| mlp_M2048 | S1c,S2c | — | 0.933 / 1.036 | 0.909 / 1.027 | 0.975 / 0.991 | 0.975 / 0.991 | 19.1% | — | — | （无预期值） |
| mlp_M4096 | S1c,S2c | — | 0.979 / 1.047 | 0.927 / 0.987 | 0.947 / 0.943 | 0.948 / 0.943 | 2.4% | — | — | （无预期值） |
| mlp_M8192 | S1c,S2c | — | 0.982 / 1.026 | 0.927 / 0.974 | 0.944 / 0.949 | 0.944 / 0.949 | 1.3% | — | — | （无预期值） |

判定规则（脚本）：主比值 = M ≥ 2048 的格子用漂移归一化的 fix/main，其余用原始 fix/main；慢于 main = 两列主比值都 > 1 + max(1%, 进程极差)；达到预期 = 两列主比值都 ≤ 预期 规则/V2 + max(0.02, 进程极差)。“归因标噪声”= ATTRIBUTION 末表该格的噪声列为“是”（预期值本身来自噪声大的批次）。


**锁与重叠检查（pod `~/locks/gpulock.log` 快照，按完整前缀 `aniya B300-route:` 匹配本任务）**

本任务持锁 24 次；与其他持锁区间重叠 0 次。

| 开始 | 结束 | 标签 | FREE 行 |
|---|---|---|---|
| 2026-12-11T06:33:11Z | 2026-12-11T06:34:05Z | bitcmp PDL on: main + fix (save outputs) | rc 0 |
| 2026-12-11T06:42:10Z | 2026-12-11T06:42:53Z | bitcmp PDL off: main + fix (SHA only) | rc 0 |
| 2026-12-11T06:52:18Z | 2026-12-11T06:54:41Z | parity x3 + tests/dense correctness x3 | rc 0 |
| 2026-12-11T06:56:47Z | 2026-12-11T07:02:53Z | sup S1a1 (sup_a1.txt) | rc 0 |
| 2026-12-11T07:02:53Z | 2026-12-11T07:03:42Z | pytest dense correctness (85e6b6c test file) fix / main / fix PDL off | rc 0 |
| 2026-12-11T07:05:53Z | 2026-12-11T07:11:51Z | sup S1a2 (sup_a2.txt) | rc 0 |
| 2026-12-11T07:14:58Z | 2026-12-11T07:22:41Z | sup S1b (sup_b.txt) | rc 0 |
| 2026-12-11T07:26:28Z | 2026-12-11T07:31:16Z | sup S1c (sup_c.txt) | rc 0 |
| 2026-12-11T07:32:16Z | 2026-12-11T07:46:57Z | i12 roles 1-3/6 (030,main,fix) | rc 0 |
| 2026-12-11T07:47:57Z | 2026-12-11T08:02:36Z | i12 roles 4-6/6 (fix,main,030) | rc 0 |
| 2026-12-11T08:03:36Z | 2026-12-11T08:15:08Z | run_perf dense_A 1-2/6 (030,main) | rc 0 |
| 2026-12-11T08:16:09Z | 2026-12-11T08:26:37Z | run_perf dense_A 3-4/6 (fix,fix) | rc 0 |
| 2026-12-11T08:27:37Z | 2026-12-11T08:39:08Z | run_perf dense_A 5-6/6 (main,030) | rc 0 |
| 2026-12-11T08:40:08Z | 2026-12-11T08:52:23Z | run_perf dense_B 1-6/6 (030,main,fix,fix,main,030) | rc 0 |
| 2026-12-11T08:53:23Z | 2026-12-11T09:08:38Z | run_perf mlp_fwd 1-6/6 (030,main,fix,fix,main,030) | rc 0 |
| 2026-12-11T09:09:38Z | 2026-12-11T09:15:40Z | sup S2a1 (sup_a1.txt) | rc 0 |
| 2026-12-11T09:16:40Z | 2026-12-11T09:22:35Z | sup S2a2 (sup_a2.txt) | rc 0 |
| 2026-12-11T09:23:35Z | 2026-12-11T09:28:28Z | sup S2c (sup_c.txt) | rc 0 |
| 2026-12-11T09:29:28Z | 2026-12-11T09:42:05Z | run_perf dense_C 1-2/6 (030,main) | rc 0 |
| 2026-12-11T09:43:05Z | 2026-12-11T09:54:49Z | run_perf dense_C 3-4/6 (fix,fix) | rc 0 |
| 2026-12-11T09:55:49Z | 2026-12-11T10:08:31Z | run_perf dense_C 5-6/6 (main,030) | rc 0 |
| 2026-12-11T16:03:20Z | 2026-12-11T16:06:55Z | correctness r2 (bitcmp, parity x2, tests x3) | rc 0 |
| 2026-12-11T16:08:36Z | 2026-12-11T16:18:14Z | i12 roles r2 1-2/4 (main,fix) | rc 0 |
| 2026-12-11T16:19:14Z | 2026-12-11T16:28:50Z | i12 roles r2 3-4/4 (fix,main) | rc 0 |

没有 FREE 行的持锁（被我中止的那一次，见 commands.txt 的 INCIDENT 行；那次的输出已作废、未进入任何表）：2026-12-11T06:48:14Z parity fix default

测量窗口（补测 / 逐位批次的 jobs.log BATCH START–END、官方运行 manifest 的 start–end、Issue #12 各格 timing_window 的最早–最晚）共 41 个，落在本任务某个 HOLD–FREE 区间之外的：0 个。


## 10. 结论与局限

- 逐位比对：PDL 开全部逐位相同 = 是；PDL 关全部 SHA 相同 = 是（第 5 节）。
- 门禁结果与 main 相同 = 是（第 6 节）。
- parity_fix_default: all_pass = True
- parity_fix_pdl_off: all_pass = True
- parity_main_default: all_pass = True
- parity_fix_default_r2: all_pass = True
- parity_fix_pdl_off_r2: all_pass = True
- test_dense_correctness_fix: 7 个用例，失败 1，错误 0，失败用例 ['test_dense_k0_and_sm100_linear_fp8_misaligned_residual']
- test_dense_correctness_fix_pdl_off: 7 个用例，失败 1，错误 0，失败用例 ['test_dense_k0_and_sm100_linear_fp8_misaligned_residual']
- test_dense_correctness_main: 7 个用例，失败 1，错误 0，失败用例 ['test_dense_k0_and_sm100_linear_fp8_misaligned_residual']
- test_dense_correctness_fix_r2: 7 个用例，失败 1，错误 0，失败用例 ['test_dense_k0_and_sm100_linear_fp8_misaligned_residual']
- t85e_dense_correctness_fix: 7 个用例，失败 0，错误 0，失败用例 无
- t85e_dense_correctness_fix_pdl_off: 7 个用例，失败 0，错误 0，失败用例 无
- t85e_dense_correctness_main: 7 个用例，失败 0，错误 0，失败用例 无
- t85e_dense_correctness_fix_r2: 7 个用例，失败 0，错误 0，失败用例 无
- t85e_dense_correctness_fix_pdl_off_r2: 7 个用例，失败 0，错误 0，失败用例 无
- 上面 bdc58b3 版测试文件的那 1 个失败（test_dense_k0_and_sm100_linear_fp8_misaligned_residual）在 main 上同样失败，原因是该测试在 sm_100 上调用了只属于 sm_120 的 linear_mxfp8_bf16x；main 的纯测试提交 85e6b6c 已修，用那个版本的测试文件（t85e_*）fix / main 全部通过。
- 官方四个步骤 496 个点里，本会话 V2/0.3.0 > 1.02 的点数：main 94 → fix 44（第 7 节）。
- 官方 A-B-B-A 里比 main 慢到超出会话噪声的（格子, 列）：无（第 7 节）。
- Issue #12 第一组（fix = 2433b2b）里比 main 慢到超出噪声的：['o:M576:fso_today', 'o:M576:fso_epi', 'o:M576:fso_epi_2b']——即 R2 在 wo / o M=576 的两波问题，已由 614a2d8 修掉（该格在 HEAD 上回到 main 路由）。
- Issue #12 第二组（最终树 HEAD）里比 main 慢到超出会话噪声的（角色, M, 臂）：无（第 8 节）。
- 补测里判为慢于 main 的格子：无；未达 ATTRIBUTION 预期的格子：无（第 9 节）。
- 锁：本任务持锁 24 次，最长 15.2 分钟，与其他持锁区间重叠 0 次；测量窗口 41 个，落在自己持锁区间外的 0 个。另有一次事故：06:48Z 我中止自己的 parity job 时只杀了 gpulock/flock，parity 进程在锁外又占卡约 16 s，使 gcmoe-eval 的 12 个格子失败（commands.txt INCIDENT 行；那次 parity 作废，未进入任何表）。

局限（不是数据结论）：
- 只改 identity 调用；带 bias / residual / activation 的 epilogue 路线、`linear_quantized`（qout 路由）没有改，也没有测。
- 网格外的 M（第 4 节扫描足迹里非粗体的区间）路由也会变，但没有实测；规则按波数写，网格外的点与同一 m_cl 的网格点同一种波数结构。
- R7 三个单格只按精确 (M, N, K) 改；归因建议以后并入 R5 的代价模型重拟。
- K1（kernel 本体比 cuBLAS nvjet 慢的 12 格）和 N0 不在本任务范围；R2 之后 V2 swap-AB 持久 kernel 本体比 vendored FlashInfer 慢的问题另立任务。

