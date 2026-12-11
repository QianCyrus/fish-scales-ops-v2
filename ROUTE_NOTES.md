# ROUTE_NOTES：B300（sm_100f / sm_103）dense 路由修复 R1–R7（identity 调用）

分支 `opt/b300-route`（基于 main `bdc58b3`，本地提交，未推送）。只改 `python/fish_scales_ops/_ops/dense/sm100.py`，不加 kernel、不改调优表；
AOT 产物 `libfso_kernels_sm100.so` 与 main 逐字节相同（sha256 7a796555…）。依据：已通过两轮审核的归因
`~/fso-work/rebench_b300/runs/perf/attribution_b300/ATTRIBUTION.md`（r2）和交接文档 `HANDOFF_ROUTE_IMPL.md`。

本文件的数据部分（第 4–9 节）由 `runs/perf/b300_route/make_notes.py` 从原始文件生成（`make_tables.py` → `gen/*.md`），
原始数据与脚本在 worktree 的 `runs/perf/b300_route/`（该目录被 `.gitignore` 忽略，不在提交里）。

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
| 2 | R2 | 原路由 == `sm100_sp_256x64_c2x1_id` 且 256 < M ≤ 640 且 N ≤ 2048 且 K ≥ 4096 | `sm100_peak_256x64_c2x1_id`（kind peak） | slots |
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

## 1. 路由差异（CPU，`route_diff.py`；main = bdc58b3，fix = opt/b300-route HEAD）

- 格子来源：官方整张表（dense_A/B/C、mlp_fwd；MoE shared expert 的 1024x2048 / 2048x512 就是 dense_C 的 shared_* 行）与 Issue #12 roles（tower 角色 × TOWER_MS，LLM qkv/o 与 qkv_tp2/o_tp2 × decode+extend 网格；每个角色 identity 调用 `today`，带 epilogue 的角色另有 `epi` 调用），共 503 个 job、388 个不同的 (M, N, K, epilogue) 调用。
- 改变的 job：53 个（官方表 34，Issue #12 19）；全部是 identity 调用。其余 450 个 job 的 (kernel, kind, extra) 与 main 完全相同；PDL 开/关、weights_ready 真/假四种组合都比过，脚本检查出的问题数 = 0。

### 1a. 官方表里改变的格子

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

### 1b. Issue #12 roles 里改变的格子（全部是 identity 调用；fc1/fc2 只有 `today` 臂是 identity，生产用的 epi 臂不变）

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
| llm_tp1:o | today | 2048×4096 | 576 | R2 | sp_256x64_c2x1（1） | peak_256x64_c2x1（74） |

带 epilogue 的 job 36 个，改变 0 个（`problems` 检查：epilogue 调用的 kernel 一旦不同就报错）。


### 1c. 单独列出：音频塔 conv_out（1280×7680）、identity fc2（1280×5120）、表外的 wo（2048×4096）

逐个 M 扫描（M = 1..16384，identity，weights_ready 真；假时改变集合相同，脚本已核对）：

| 形状 | 改变的 M 区间 | main kernel → fix kernel | 其中在 Issue #12 网格上的 M | 规则 |
|---|---|---|---|---|
| fc2（identity） 1280×5120 | 385–640 | sp_256x64_c2x1 → peak_256x64_c2x1 | 533 | R2 |
| conv_out 1280×7680 | 385–640 | sp_256x64_c2x1 → peak_256x64_c2x1 | 533 | R2 |
| wo / gdn_out 2048×4096 | 257–576 | sp_256x64_c2x1 → peak_256x64_c2x1 | 288, 320, 352, 384, 416, 448, 512, 576 | R2 |

说明：conv_out / fc2 在 M = 257–384 由 Tier 0b 的 split-K（sk_128x64_s2）接住，不变；M = 385–448 不在 Tier 0b（它只到 M ≤ 384），落到 sp_256x64_c2x1，所以 R2 从 M = 385 起生效（交接文档写的 448–640 偏窄）。


### 1d. 全部形状的扫描足迹（M = 1..16384，identity；只列改变的区间；粗体 = 官方表或 Issue #12 网格上的 M）

| N×K | 改变的 M 区间（main → fix） |
|---|---|
| 1280×5120 | 385–640 sp_256x64_c2x1→peak_256x64_c2x1（网格上：**533**） |
| 1280×7680 | 385–640 sp_256x64_c2x1→peak_256x64_c2x1（网格上：**533**） |
| 2048×512 | 2305–4736 peak_128x128_c1x1→peak_128x256_c1x1（网格上：**4096**）; 4737–16384 peak_128x128_c1x1→peak_256x192_k256_c2x1（网格上：**8192**） |
| 2048×4096 | 257–576 sp_256x64_c2x1→peak_256x64_c2x1（网格上：**288, 320, 352, 384, 416, 448, 512, 576**） |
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

## 2. 逐位比对（B300；main 与 fix 各一个进程，各自保存输出，之后在第三个进程里比较）

- PDL 开（`pod/bits/cmp_pdl_on_main_vs_fix.json`）：235 个 (格子, 调用)，路由改变 235，输入相同 235，输出 SHA-256 相同 235，逐元素 `torch.equal` 相同 235/235，涉及 split-K 0，全部有限 235，同进程重复调用逐位相同 235。
- PDL 关（`FSO_DISABLE_PDL=1`，`pod/bits/cmp_pdl_off_main_vs_fix.json`，只记 SHA-256）：235 个，路由改变 235，输入相同 235，输出 SHA-256 相同 235，split-K 0。
- main 自己 PDL 开 vs 关的输出 SHA 相同：235/235。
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
| wo2k_M576（2048×4096） | llm_tp1:o | sp_256x64_c2x1 → peak_256x64_c2x1 | Sm100SwapABPersistentGemm 2566432 → Sm100PeakGemm 2566432 | 5/5 | 5/5 |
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

### 门禁（`build/gates.py`，CPU；fix 与 main 各跑一次）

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


## 3. 官方 parity 与 tests/dense correctness（B300）

| 运行 | 文件 | total | passed | failed | all_pass | PDL |
|---|---|---:|---:|---:|---|---|
| parity_fix_default | `pod/parity/parity_fix_default.json` | 198 | 198 | 0 | True | 开 |
| parity_fix_pdl_off | `pod/parity/parity_fix_pdl_off.json` | 198 | 198 | 0 | True | 关（V2 worker 带 FSO_DISABLE_PDL=1） |
| parity_main_default | `pod/parity/parity_main_default.json` | 198 | 198 | 0 | True | 开（main，参照） |

| pytest | 文件 | tests | failures | errors | skipped | 失败用例 |
|---|---|---:|---:|---:|---:|---|
| test_dense_correctness_fix | `pod/tests/test_dense_correctness_fix.xml` | 7 | 1 | 0 | 0 | test_dense_k0_and_sm100_linear_fp8_misaligned_residual |
| test_dense_correctness_fix_pdl_off | `pod/tests/test_dense_correctness_fix_pdl_off.xml` | 7 | 1 | 0 | 0 | test_dense_k0_and_sm100_linear_fp8_misaligned_residual |
| test_dense_correctness_main | `pod/tests/test_dense_correctness_main.xml` | 7 | 1 | 0 | 0 | test_dense_k0_and_sm100_linear_fp8_misaligned_residual |
| t85e_dense_correctness_fix | （缺） | | | | | |
| t85e_dense_correctness_fix_pdl_off | （缺） | | | | | |
| t85e_dense_correctness_main | （缺） | | | | | |

- `test_dense_correctness_*`：本分支（= bdc58b3）自己的测试文件。`t85e_dense_correctness_*`：同一测试目录，但 `tests/dense/test_dense_correctness.py` 换成 main 在 bdc58b3 之后的纯测试提交 85e6b6c（main 5fcc850）的版本——它把 `linear_mxfp8_bf16x(K=0)` 这一例限定在 sm_120（sm_100 上该入口按契约拒绝一切调用），bdc58b3 版在 B300 上必然失败且会截断该用例后面的检查；`pod/mk_t85e.sh` 建这两个测试根（python/ 是指向被测树的符号链接）。
- 链日志 `chain_*.sub.log` 里的 `rc=` 是 `$(date)` 的返回码（写法问题），不代表子步骤结果；结果以上面的 json / junit xml 为准。


## 7. 性能：官方 run_perf A-B-B-A（0.3.0 / main / fix）

## 4. 官方 run_perf：0.3.0 / main / fix 按 A-B-B-A 交错（每个步骤 030, main, fix, fix, main, 030 六次独立运行）

（官方 A-B-B-A 数据不全：dense_A: 0/6, dense_B: 0/6, dense_C: 0/6, mlp_fwd: 0/6）


### 4c. 官方运行清单（manifest）

| 运行 | 开始 | 结束 | status | fso_path | 继承外层锁 | 步骤 (exit, rows, error_rows) |
|---|---|---|---|---|---|---|


## 8. 性能：Issue #12 roles（含音频塔 conv_out）

## 5. Issue #12 roles bench（官方 `bench_issue12_dense.py --run --roles conv_out,fc1,fc2,qkv,o`），0.3.0 / main / fix A-B-B-A

（Issue #12 A-B-B-A 数据不全：r1, r2, r3, r4, r5, r6 缺）


## 9. 性能：补测（M ≥ 2048 计算型格子每臂 3 进程 × 2 批，cuBLAS 漂移归一化；其余改动格子与 MLP 块）

## 6. 补测：官方 worker 同会话交错（每格 030;main;fix;fix;main;030;030;main;fix = 每臂 3 个进程；批次 S1、S2）

比值 = 该批该臂各进程中位数之比；归一化 = fix/main ÷ 同进程 cuBLAS 列（GEMM：smm_mxfp8；MLP：smm）的 fix/main；多批取几何平均。进程极差 = 该批该臂进程间 (max/min − 1) 的最大值。预期 = ATTRIBUTION r2 §3 末表（R7 格子取 R7 表的 P2 行）的规则/V2、规则/0.3.0。

| 格子 | 批次 | fix 的 GEMM kernel（CUPTI grid） | main/0.3.0 bs / mx | fix/0.3.0 bs / mx | fix/main bs / mx | 归一化 fix/main bs / mx | 进程极差（最大） | 预期 规则/V2 bs / mx | 预期 规则/0.3.0 bs / mx | 判定 |
|---|---|---|---|---|---|---|---:|---|---|---|

判定规则（脚本）：主比值 = M ≥ 2048 的格子用漂移归一化的 fix/main，其余用原始 fix/main；慢于 main = 两列主比值都 > 1 + max(1%, 进程极差)；达到预期 = 两列主比值都 ≤ 预期 规则/V2 + max(0.02, 进程极差)。“归因标噪声”= ATTRIBUTION 末表该格的噪声列为“是”（预期值本身来自噪声大的批次）。


## 7. 锁与重叠检查（pod `~/locks/gpulock.log` 快照，按完整前缀 `aniya B300-route:` 匹配本任务）

本任务持锁 3 次；与其他持锁区间重叠 0 次。

| 开始 | 结束 | 标签 | FREE 行 |
|---|---|---|---|
| 2026-12-11T06:33:11Z | 2026-12-11T06:34:05Z | bitcmp PDL on: main + fix (save outputs) | rc 0 |
| 2026-12-11T06:42:10Z | 2026-12-11T06:42:53Z | bitcmp PDL off: main + fix (SHA only) | rc 0 |
| 2026-12-11T06:52:18Z | 2026-12-11T06:54:41Z | parity x3 + tests/dense correctness x3 | rc 0 |

没有 FREE 行的持锁（被我中止的那一次，见 commands.txt 的 INCIDENT 行；那次的输出已作废、未进入任何表）：2026-12-11T06:48:14Z parity fix default


## 10. 结论与局限

- 逐位比对：PDL 开全部逐位相同 = 是；PDL 关全部 SHA 相同 = 是（第 5 节）。
- 门禁结果与 main 相同 = 是（第 6 节）。
- parity_fix_default: all_pass = True
- parity_fix_pdl_off: all_pass = True
- parity_main_default: all_pass = True
- test_dense_correctness_fix: 7 个用例，失败 1，错误 0，失败用例 ['test_dense_k0_and_sm100_linear_fp8_misaligned_residual']
- test_dense_correctness_fix_pdl_off: 7 个用例，失败 1，错误 0，失败用例 ['test_dense_k0_and_sm100_linear_fp8_misaligned_residual']
- test_dense_correctness_main: 7 个用例，失败 1，错误 0，失败用例 ['test_dense_k0_and_sm100_linear_fp8_misaligned_residual']
- 官方 A-B-B-A：数据不全，未判定（第 7 节）。
- Issue #12 roles：数据不全，未判定（第 8 节）。
- 补测里判为慢于 main 的格子：无；未达 ATTRIBUTION 预期的格子：无（第 9 节）。
- 锁：本任务持锁 3 次，最长 2.4 分钟，与其他持锁区间重叠 0 次。

局限（不是数据结论）：
- 只改 identity 调用；带 bias / residual / activation 的 epilogue 路线、`linear_quantized`（qout 路由）没有改，也没有测。
- 网格外的 M（第 4 节扫描足迹里非粗体的区间）路由也会变，但没有实测；规则按波数写，网格外的点与同一 m_cl 的网格点同一种波数结构。
- R7 三个单格只按精确 (M, N, K) 改；归因建议以后并入 R5 的代价模型重拟。
- K1（kernel 本体比 cuBLAS nvjet 慢的 12 格）和 N0 不在本任务范围；R2 之后 V2 swap-AB 持久 kernel 本体比 vendored FlashInfer 慢的问题另立任务。

