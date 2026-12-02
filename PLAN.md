# fso_v2 计划书 · 第一阶段：RTX 5090（sm_120）

| 项 | 内容 |
|---|---|
| 状态 | 草案 v0.1（2026-12-02） |
| 基线版本 | fish-scales-ops 0.3.0（master `a2f2334`，2026-11-09） |
| 目标 | 用 CuTe DSL + AOT 从零重写；第一阶段只做 RTX 5090（sm_120） |
| 硬约束 | 对外接口与 0.3.0 完全一致；在相同 workload 下，性能不低于 0.3.0 |
| 工作目录 | `~/fso_v2`（本地同步镜像 `/Users/aniya/agy_fso/fso_v2`） |

> 本计划书按用户定稿存档，严格指导 Phase 0 – Phase 7 全流程执行。
> 核心四项决定：
> 1. **CuTe DSL + AOT**：全部 kernel 用 CuTe DSL 编写，构建期 AOT 编译，运行期零编译。
> 2. **混合路由**：形状/数据相关决定在 kernel 内完成；host 仅做合法性检查、静态查表选 kernel、组装参数包、分配 workspace 并 launch。
> 3. **组合 B**：55 个 raw op + 4 个 Python custom op 在 Python 用 `torch.library` 重新注册，名字与 schema 与 0.3.0 逐字一致，kernel 通过 TVM-FFI 调用。
> 4. **先保接口，后加功能**：通信、新模块、新格式等在接口对齐后再单独立项。
