# Astra SFT v2 Cognition-Enhanced 训练前验证报告

生成时间：2026-11-17
验证主机：notebook-a3c4（8×910B3，仅用于验证，不干扰 pb-3 上的 V2 训练）

## 1. 目标

在 V2 数据集（`data/agent_sft_v2_A`）基础上**增量**增加四类认知监督
（Feedback / Observed / Why / Plan），保留 V2 原有 Action 监督与全部超参。
V2 原始文件与 V2 训练任务均未被触碰。

## 2. 数据

| 项 | 值 |
|---|---|
| 父数据集 | `data/agent_sft_v2_A`（只读复用，未修改） |
| 认知标注 | `data/agent_sft_v2_A_cog/cognition.jsonl`（35,232 条，与 V2 turns 一一对应） |
| 训练样本 | 32,681（与 V2 完全一致，episode 集合逐字相同） |
| train/val | 997 / 52 episode（沿用 V2 划分，未重新随机） |

### 2.1 四类认知标注的来源与覆盖率

| 字段 | 来源 | 覆盖 | 依据 |
|---|---|---|---|
| Feedback | `trace_annotated` | 35,232 / 35,232（100%） | 上一轮真实 receipt 的确定性摘要（ok/stopped/失败 substep/outcome/pos_err_mm/stop_reason/双臂 tcp/gripper）。首轮写 `NONE`，不编造 |
| Observed | `original_teacher` 15,109 / `UNKNOWN` 20,123 | 42.9% 有原文 | 教师自己的 `arguments.evidence`（clearance / target_unchanged）逐字使用；无证据写 `UNKNOWN` |
| Why | `trace_annotated` | 100% | 由上一轮 receipt 的真实失败/成功事实 + 当前动作首个 step 推出，不生成无依据推测 |
| Plan | `trace_annotated` | 100% | 由当前真实 tool call 确定性转换（工具名、步数、前 3 步、参数要点），**与 Action 构造性一致** |

`observed_unknown = 20,123` 是**诚实标记**，不是缺失掩盖：这些 turn 的教师记录里确实没有视觉证据，
按目标要求以 `UNKNOWN` 参与监督（教模型承认不确定），未编造任何坐标或物体状态。

### 2.2 时间因果（未来信息泄漏）

- Feedback 只引用 `turn_id - 1` 的 receipt：泄漏检查 **0 例**
- 当前 turn 的 `tool_execution` 不进入当前输入（沿用 V2 组织方式）
- Observed/Why/Plan 只依赖当前 turn 及更早信息

## 3. 训练目标结构

assistant 目标按固定顺序拼接，**V2 原文与原生 tool_call 原样保留在末尾**：

```
<feedback> ... </feedback>
<observed> ... </observed>
<why>     ... </why>
<plan>    ... </plan>

{教师原始 text（未修改）}
<tool_call>{"name": ..., "arguments": {...}}</tool_call>   ← 原生模板渲染
```

`wrap_cognition()` 与 order 检查在 201 个抽样 turn 上验证：
块顺序正确、V2 原文完整保存在末尾（`endswith` 逐字断言通过）。

## 4. Smoke 验证结果（8 卡 DDP，8 optimizer steps）

### 4.1 训练健康

| 指标 | 值 |
|---|---|
| world size | 8（真实 HCCL DDP） |
| global batch | 8 × micro 1 × accum 2 = **16** |
| LoRA | 252 模块 / 66,060,288 可训练 / 4,503,876,096 总参 = **1.47%** |
| loss | 1.87 → 1.60 → 2.28（正常波动，无 NaN/Inf） |
| gnorm | 2.67–2.91（正常） |
| seq_len | 3,925–4,654（远低于 8192） |
| skipped_overlong | 0 |
| checkpoint | 8 个文件，264,320,456 B，OBS 上传 `obs_ok=true` `files=8` |
| adapter 重载 | **504/504 tensors 非零**，max_abs=1.98e-02 |

### 4.2 五类监督的数学验证（关键）

对全部 8 个 step 验证两个不变量：

| Step | target tokens | 五类之和 | 划分 | 加权均值 vs 报告 loss | 结论 |
|---:|---:|---:|---|---|---|
| 1 | 289 | 289 | OK | 1.8711 vs 1.8695 | OK |
| 2 | 233 | 233 | OK | 2.0290 vs 2.0291 | OK |
| 3 | 223 | 223 | OK | 2.5449 vs 2.5479 | OK |
| 4 | 280 | 280 | OK | 2.1295 vs 2.1292 | OK |
| 5 | 372 | 372 | OK | 1.6707 vs 1.6724 | OK |
| 6 | 253 | 253 | OK | 1.6747 vs 1.6755 | OK |
| 7 | 341 | 341 | OK | 1.5979 vs 1.6002 | OK |
| 8 | 176 | 176 | OK | 2.2806 vs 2.2810 | OK |

**违规数 0/8，0/8。推导出两条结论：**

1. `sum(span_tokens) == target_tokens` → 五类**精确划分**目标序列，无遗漏、无重叠，
   不存在「字段只在 JSON 里、没进 labels」的情况。
2. `Σ(span_loss × tokens) / 总tokens == 模型报告 loss` → 报告的总 loss **恰好**是五类
   之和，说明 V2 的 assistant-only CE 语义被完整保留，认知监督没有稀释或覆盖 Action。

### 4.3 各类独立 loss（step 8 示例）

| 类别 | loss | tokens |
|---|---:|---:|
| feedback | 4.2051 | 39 |
| observed | 4.1905 | 21 |
| why | 2.7639 | 36 |
| plan | 1.4609 | 32 |
| action | 0.0654 | 48 |

action loss 显著低于其余四类，符合预期：工具调用格式高度固定，base 模型已很熟练；
四类认知是新增能力，初始 loss 高属正常。

## 5. 推理检查（重要限制说明）

用 smoke adapter 对真实样本做 greedy 生成，输出为：

```
I'll push the set square against the three blocks ...
<tool_call>{"name": "measure", "arguments": {...}}</tool_call>
```

**没有出现四个认知块。** 这是**预期结果**，不是缺陷：

- 仅训练 8 个 optimizer step，梯度累积更新量远不足以覆盖预训练分布
- 目标要求的「推理输出顺序正确」只能在**正式训练完成后**验证
- 该检查项在本轮如实标记为 **NOT VERIFIED（需正式训练后复检）**

已确认的事实：adapter 可加载、原生 tool_call 格式未损坏（`name=measure` 在
interface.json 中、`arguments` 可 JSON 解析）、生成可被原执行系统解析。

## 6. 未做与不做

- 未提交正式训练（等待人工检验授权）
- 未修改 V2 任何文件、数据、manifest 或 checkpoint
- 未触碰 pb-3 上的 V2 训练（该训练同时在跑，step 1,660+）
- 未启动任何评测/消融

## 7. 待人工检验项

1. 四类认知标注的**内容质量**（建议抽查 100 个 turn，覆盖首轮/失败后/成功后/多图/无证据）
2. `UNKNOWN` 占 57.1% 的 Observed 是否可接受，或需要从其他真实证据（如 measure 回执）补充
3. 16 卡提交方式确认（详见提交方案）

## 8. 文件清单（新增，V2 文件均未改动）

```
src/build_agent_sft_v2_cog.py        认知标注生成器
src/agent_sft_v2_cog_dataset.py      Dataset+Collator（含五段 span 边界）
src/agent_sft_v2_cog_train.py        训练入口（含 _span_losses 五类统计）
src/agent_sft_v2_cog_view_index.py   ViewIndex（V2 的独立副本）
src/precheck_cog.py                  训练前数据检查
src/verify_cog.py                    标注质量/泄漏检查
src/verify_span_identity.py          五类划分与 loss 恒等式验证
src/audit_cog_evidence.py            证据可用性审计
data/agent_sft_v2_A_cog/
  cognition.jsonl / manifest_cog.json / coverage_report.json
```
