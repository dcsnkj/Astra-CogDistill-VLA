# Reasoning R-v2 训练记录

更新时间：2026-11-14

## 目的

修复旧 R 组的 reasoning 监督路径，保留旧 checkpoint 作为历史错误实现，不覆盖：
- 新训练目录：\`checkpoints/qwen35_astra_reasoning_v2/\`
- 启动脚本：\`scripts/train_reasoning_v2.sh\`
- 正式评测脚本：\`src/evaluate.py\`

## 已修复

1. \`src/dataset.py\` 新增 \`reasoning_to_json()\`，将实际存在的 \`observed/why/plan\` 放进 cognition JSON；没有真实消息字段的 step 不伪造文本。
2. 删除 \`StepDataset.__getitem__()\` 中覆盖 \`build_prompt()\` 的旧逻辑，训练和推理统一使用 \`build_prompt()\`。
3. \`src/evaluate.py\` 在 reasoning 模式加载 \`data/manifests/reasoning.jsonl\`，生成预算提高到 256，并统计 reasoning 字段的标签数量、非空输出率和 exact match。
4. 预测文件在 reasoning 模式保留更长的输出片段，便于检查完整文本。

## 监督数据核验

训练集仍是 Part A，经过原有过滤和 episode-level validation 后为 20,600 条。

在这 20,600 条里：
- 有公开 teacher message 的 step：1,957
- 有 observed 标签：354
- 有 why 标签：354
- 有 plan 标签：1,957
- after-failure message：558

注意：当前数据构造中 \`diagnosis\` 与 \`observation_evidence\` 来自同一段因果从句，故 why 与 observed 是重复文本，不是两份独立人工标注。R-v2 学习的是公开 agent message 的可观察自我解释，不是隐藏 CoT。

Reasoning target 的 token 长度（仅 reasoning JSON，不含 action）：
- P50 61
- P90 76
- P95 83
- P99 98
- Max 123

训练 max_len=1152，评测 max_new_tokens=256。

## Smoke 检查

- Python compile：\`src/dataset.py\`、\`src/evaluate.py\` 通过
- Dataset 输出：\`n_train=20,600\`
- Sample target：已验证实际包含 observed/why/plan
- Prompt：已验证 reasoning 训练样本包含 reasoning 专用提示，并共用 build_prompt()
- 3-step train smoke：完成 3 steps，loss 2.65744 → 1.14398 → 1.17566，写出 \`checkpoints/_smoke_reasoning_v2/final\`
- 5-sample reasoning-only eval smoke：新评测路径成功，5 个不同 episode/task/layout 均有三种真实字段标签，临时模型 5/5 产生非空 observed/why/plan；exact match 为 0（该 smoke checkpoint 仅训练 3 步，不能当最终效果）

## 正式训练配置

- Backbone：Qwen3-VL-4B-Instruct
- LoRA：r=32，alpha=64，252 个语言塔模块
- 可训练参数：66,060,288
- optimizer：AdamW
- LR：1e-4
- bs=4，accum=4，有效 batch=16
- max_steps=900
- image size=336
- max_len=1152
- action loss weight=1.0
- reasoning/cognitive block weight=0.5
- 独立 shard 训练，不是 DDP

NPU 0 正被另一训练任务使用，因此本次四个 shard 使用 NPU 1、2、3、4：
- shard_1 → NPU 1
- shard_2 → NPU 2
- shard_3 → NPU 3
- shard_4 → NPU 4

## 正式训练结果（已完成，2026-11-15）

四个 shard 均完成 900/900 steps，均有 `ckpt-900`、`final/adapter_model.safetensors` 和 `run_summary.json`：
| Shard | n_train | steps | elapsed_s | final logged loss |
|---|---:|---:|---:|---:|
| 1 | 20,600 | 900 | 5076.6 | 0.27589 |
| 2 | 20,600 | 900 | 5120.6 | 0.30081 |
| 3 | 20,600 | 900 | 5229.0 | 0.30451 |
| 4 | 20,600 | 900 | 5239.1 | 0.28996 |

四路 adapter 文件均约 252.08 MiB。正式评测选用 shard_1，保持与旧单 shard 评测方式一致。训练和评测进程已经全部退出，当前 NPU 0–7 均空闲。

## 最终离线评测

### Part B reasoning 专项集

同一批 50 个样本用于 Action、Cognitive、旧 R 和 R-v2，五个类别各 10 条；50 个不同 episode、26 个 task、34 个 layout。四组预测文件的 episode_id/step 顺序逐条一致。

| 模型 | action command acc | phase acc | failure F1 | JSON/action 可解析率 |
|---|---:|---:|---:|---:|
| Action | 0.38 | N/A | N/A | 0.98 |
| Cognitive | 0.44 | 0.48 | 0.6452 | 1.00 |
| 旧 R（字段未进入 target 的版本） | 0.42 | 0.48 | 0.5806 | 1.00 |
| R-v2 | 0.52 | 0.54 | 0.5806 | 1.00 |

R-v2 相比旧 R：动作命令准确率 +10 个百分点、phase +6 个百分点；failure F1 无提升。配对 McNemar 检验中 R-v2 对旧 R 的 p=0.125；对 Action p=0.1435；对 Cognitive p=0.3877。因此当前差异只能视为这 50 条样本上的描述性提升，未达到统计显著。

### R-v2 原历史 50 条样本

R-v2：JSON/action 可解析率 1.00，action command acc=0.68，phase acc=0.58，failure F1=0.7273。
同一历史样本上的旧 R：action command acc=0.66，phase acc=0.56，failure F1=0.7879。逐条样本完全匹配，配对 McNemar p=1.0，不能认为 R-v2 在该历史集上有可靠提升。
该历史 50 条实际只覆盖 7 个 episode、7 个 task、2 个 layout，覆盖宽度明显弱于专项集。

## 关键负结果：解释字段仍未学出来

专项集 50 条每一条都具备真实的 observed/why/plan 标签；但 R-v2 的预测输出中：
- observed：0/50 非空
- why：0/50 非空
- plan：0/50 非空

旧 R 也为 0/50。另用同一个 R-v2 checkpoint 做强制字段提示诊断，明确要求第一段 JSON 必须包含 observed/why/plan，5 个不同类别样本仍然 0/5 输出这些字段。因此不能把 R-v2 宣称为成功的 reasoning/text distillation。

训练 target 路径本身已通过样本级检查，实际样本确实含三字段；但 20,600 条训练样本中只有 1,957 条含公开 teacher message，只有 354 条含 observed/why，约 90.5% 的样本不含这类解释字段。标签稀疏且“可省略解释字段”的训练样本占主导，是当前模型仍然默认省略字段的一个合理解释，但尚不能据此断言唯一根因。

## 结论边界

1. R-v2 完整训练成功，adapter 和权重更新有效。
2. 离线动作命令及 phase 指标较旧 R 有小幅提升，但配对检验不显著。
3. observed/why/plan 的生成目标没有实现，不能作为 reasoning distillation 成功结果。
4. 所有指标都是 Part B step-level 离线指标，不是 RoboDojo task success rate，也不代表闭环机器人成功率。

## 结果文件

- `reports/evalB_action_r2cohort.json`
- `reports/evalB_cog_r2cohort.json`
- `reports/evalB_r_old_r2cohort.json`
- `reports/evalB_r_v2_r2cohort.json`
- `reports/evalB_r_v2_legacy50.json`
- 对应预测：同目录下各自的 `*_preds.json`
- 训练日志：`checkpoints/qwen35_astra_reasoning_v2/shard_*/train.log`


## R-v3 追加结果

详见 reports/REASONING_V3_DENSE300_RESULTS.md。R-v3 将三字段输出率和区分率提高到 50/50，但语义匹配仍弱，且动作/phase 明显退化。
