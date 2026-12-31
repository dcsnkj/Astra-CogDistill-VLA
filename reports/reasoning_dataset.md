# Reasoning 蒸馏数据集（D3/D4）

生成时间：2026-11-14　|　文件：`data/manifests/reasoning.jsonl`

## 数据边界（必须说明）

教师**内部 CoT 未公开**（官方原文：reasoning encrypted, empty summaries）。
本数据集蒸馏的是 **Agent 对外发布的消息**（`agent_message`），不是隐藏推理。
每条记录带 `evidence_source="teacher_public_message"` 以便审计。

## 规模

| 项 | 数量 |
|---|---:|
| 总 reasoning 样本 | **8778** |
| 其中失败后（after_failure） | **1522** |
| 可解析出因果结构 | **1281**（14.6%）|
| 提及失败关键词 | 924 |
| Part A / Part B | 4385 / 4393 |

## 监督字段

| 字段 | 来源 | 说明 |
|---|---|---|
| `observation_evidence` | 消息的因果从句前半 | Agent 说它观察到了什么 |
| `diagnosis` | 同上 | 为什么（当前与 evidence 同源） |
| `intent` | 因果从句后半 | 接下来要做什么 |
| `next_action` | 真实 tool call | 实际执行的动作 |
| `weight` | 失败后 5.0，否则 1.0 | 失败恢复样本过采样 |

## 训练接入方式

只在 `message` 真实存在的 step 计算 reasoning loss，其余 step **不监督**
（绝不编造理由）。建议 λ_reason = 0.5，低于 λ_action=1.0，避免理由压过动作。
