# 离线评测结果（纯 Part B，已修正数据污染）

更新时间：2026-11-14 17:00　|　样本：50 条，按五维度分层（每类 10 条）

---

## 0. 重要修正说明

**此前报告的所有离线数字作废。**

原因：`evaluate.py` 用了 `val_ratio=0.05, is_val=True` 但没有指定 `split_partition`，
导致评测集**混入了 Part A（训练集）样本**。

实测污染比例：

| 结果文件 | A 侧样本 | B 侧样本 | 状态 |
|---|---:|---:|---|
| 旧 `eval_action_sft_900` | 20 | 30 | ❌ 污染 |
| 旧 `eval_cogdistill_900` | 20 | 30 | ❌ 污染 |
| 旧 `eval_action_ensemble` | 20 | 30 | ❌ 污染 |
| 旧 `eval_cogdistill_ensemble` | 20 | 30 | ❌ 污染 |
| 旧 `eval_zeroshot` | 20 | 30 | ❌ 污染 |

**修复**：`evaluate.py` 改为 `val_ratio=0.0, is_val=False, split_partition=["B"]`。
已验证评测池 = **21,305 条，全部 Part B，0 条 A**。

旧结果已移至 `reports/CONTAMINATED_OLD/`。

---

## 1. 主结果（n=50，五维度分层）

| 指标 | Zero-shot | **Model A** | **Model B** | B−A |
|---|---:|---:|---:|---:|
| JSON 合法率 | 0.10 | 0.96 | **1.00** | +0.04 |
| **Command 准确率** | 0.02 | 0.60 | **0.70** | **+0.10** |
| **Phase 准确率** | 0.00 | 0.00 | **0.58** | **+0.58** |
| Failure Precision | 0.00 | 0.00 | **0.93** | +0.93 |
| Failure Recall | 0.00 | 0.00 | **0.76** | +0.76 |
| **Failure F1** | 0.00 | **0.00** | **0.84** | **+0.84** |

**教师基准（GPT-6 Astra，Part B 实绩）**：Success Rate **0.5434**，mean score 0.6213。

---

## 2. 分维度 Command 准确率

| 维度 | Model A | Model B | Δ(B−A) |
|---|---:|---:|---:|
| Generalization | 0.60 | **0.80** | **+0.20** |
| Long-Horizon | 0.70 | 0.70 | 0 |
| Memory | 0.40 | **0.50** | +0.10 |
| **Open** | 0.60 | **0.90** | **+0.30** |
| Precision | 0.70 | 0.60 | −0.10 |

B 组在 4/5 维度持平或更好，**Open 提升最大（+0.30）**，Precision 略降（−0.10）。

> 每维度仅 10 条样本，±0.1 = 1 个样本差异，维度级结论仅作方向性参考。

---

## 3. 关键结论

### 3.1 认知能力是「从无到有」

| 能力 | Model A | Model B |
|---|---:|---:|
| Failure F1 | **0.00** | **0.84** |
| Phase 准确率 | **0.00** | **0.58** |

A 组的失败检测和阶段判断**必然是 0**，因为它的训练目标里根本没有这两个字段。
B 组在同一 backbone、同一数据、同一预算下达到 F1=0.84。

### 3.2 认知蒸馏同时提升了动作能力

B 的 command 准确率 **0.70 > A 的 0.60**（+0.10，相对提升 17%）。

在旧（污染）数据上 B 是 0.60 vs A 的 0.52（+0.08），
**干净数据上差距反而更大**，说明结论方向稳健。

### 3.3 与污染数据的对比

| 指标 | 污染（A20/B30） | 干净（纯 B） |
|---|---:|---:|
| A 的 command | 0.52 | **0.60** |
| B 的 command | 0.60 | **0.70** |
| B 的 Failure F1 | 0.72 | **0.84** |

污染数据的数字**系统性偏低**（因为混入了难度的分布不同的 A 样本）。
干净数据上各项指标都更高，且 B>A 的结论更强。

---

## 4. 复现命令

```bash
cd /path/to/workspace/Astra-CogDistill-VLA

# Zero-shot
.venvA/bin/python -u src/evaluate.py --adapter none --mode action --n 50 \
  --out reports/evalB_zeroshot.json

# Model A
.venvA/bin/python -u src/evaluate.py \
  --adapter checkpoints/qwen35_action_sft/shard_0/final --mode action --n 50 \
  --out reports/evalB_action.json

# Model B
.venvA/bin/python -u src/evaluate.py \
  --adapter checkpoints/qwen35_astra_cogdistill/shard_4/final --mode cognitive --n 50 \
  --out reports/evalB_cog.json
```

---

## 5. 边界（必须随数字一起转述）

1. **这些是离线 step 级指标**，不是机器人任务成功率。
   `command 准确率 0.70` 的含义是「猜对教师下一步用哪个命令」，
   **不等于**「机器人真的完成了任务」。
2. **样本量 50**，每维度 10 条。维度级差异（±0.1）相当于 1 个样本，不构成统计显著。
3. **只测了单模型**（shard_0 与 shard_4），未做 4-shard 集成。
4. **真实闭环 Success Rate 仍为 Pending**，需要 NVIDIA GPU 跑 Isaac Sim。
5. 留出集结果属**内部对照**，不能宣称是官方 RoboDojo 成绩（seed 0 已公开）。
