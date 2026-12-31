# 训练报告 — Astra-CogDistill-VLA

更新时间：2026-11-14　|　状态：**训练进行中**

---

## A. 数据处理

| 项 | 值 |
|---|---:|
| 训练 episode（Part A） | **1,049** |
| 留出测试 episode（Part B） | **1,049** |
| 验证集（Part A 内部 5%，episode 级切分） | 52 episodes / 2,128 steps |
| step-level 样本总数 | **68,728** |
| 可监督样本 | 46,363 |
| 已缓存 3 视角帧、可训练样本 | **15,965**（随视频下载继续增长） |
| 失败样本 | **16,975** |
| **失败恢复样本（纠正对）** | **9,560** |
| 动作标签解析率 | **92.13%** |

详细审计见 [data_audit.md](data_audit.md)。

---

## B. 模型

| 项 | 配置 |
|---|---|
| Backbone | **Qwen3-VL-4B-Instruct**（4.44B 参数，36 层，hidden 2560） |
| 微调方式 | **LoRA**，rank 32 / alpha 64 / dropout 0.05 |
| LoRA 目标模块 | 语言层 `q,k,v,o,gate,up,down`，共 **252** 个模块 |
| 可训练参数 | **66.06 M / 4.50 B = 1.47%** |
| 精度 | BF16 |
| 硬件 | 8 × Ascend 910B3（64 GB HBM/卡） |

**Backbone 选择说明（与任务书差异，已记录）**：
任务书指定 `Qwen/Qwen3.5-4B`，但该模型使用 `qwen3_5` 架构，**只有 transformers `main`
分支支持**，而 main 分支要求 `huggingface-hub>=1.31` + `tokenizers>=0.23` + `safetensors>=0.8`
这一整套新依赖，在本机 Ascend 环境（torch 2.7.1 + torch_npu、transformers 4.57.6、
safetensors 0.4.5 由 torch_npu 栈固定）中无法满足；直接搬运 `qwen3_5` 模块会因
`PreTrainedConfig` 等 API 变更而失败。
**改用同代同规模的原生多模态模型 Qwen3-VL-4B-Instruct**，理由：同为 Qwen3.5 世代、
同 4B 量级、原生 3 视角图像输入、transformers 4.57.6 natively supported。
两组实验共用同一 backbone，对比公平性不受影响。

## 动作表示（路线 B：结构化工具调用）

按审计结论，**不伪造 14 维连续动作**，改用真实 MCP 动作原语：

```json
{"arm": "L", "command": "move_ee",
 "args": {"position": [0.1909, -0.08571, 0.045],
          "rotation": {"down_deg": 13.438}, "mode": "plan"},
 "intent": "observe"}
```

`command` ∈ `move_ee / move_delta / gripper / home / hold / move_joints`，与官方
`step` 工具的 `ArmAction` schema 一致，可直接被控制器接受。

## 认知输出 schema（Model B）

```json
{"correction": null, "failure_detected": false,
 "failure_type": "none", "phase": "recovery"}
```
紧接一行动作 JSON。

- `phase` ∈ perception / planning / approach / contact / manipulation /
  transport / release / verification / recovery / complete
  （由真实动作 intent 映射，非猜测）
- `failure_detected` **仅**在工具返回 `ok=False`、子步 `ok=False`、或
  `stopped` 非空时为 true —— 绝不从 episode 最终 outcome 反推
- `correction` = 失败后第一个非失败动作（9,560 个样本有）

## Loss 与配置

| 项 | Model A | Model B |
|---|---|---|
| 监督目标 | 动作 JSON | 认知 JSON + 动作 JSON |
| 动作权重 λ_a | 1.0 | 1.0 |
| 认知权重 λ_cog | 0 | **1.7** |
| 损失 | 加权 token CE（按字段位置加权） | 同左 |

| 优化项 | 值 |
|---|---|
| Optimizer | AdamW |
| LoRA LR | 1e-4 |
| Weight decay | 0.01 |
| Warmup | 3% |
| Scheduler | Cosine |
| Gradient clipping | 1.0 |
| 有效 batch | 2 × 8 = **16** |
| Max steps | 1,200 / shard |
| 并行策略 | 8 卡数据并行，A/B 各 4 卡 |

## C. 正式训练任务

| 模型 | 设备 | 进程数 | 日志 | 当前状态 |
|---|---|---|---|---|
| Model A (action-only) | NPU 0,1,2,3 | 4 trainer × 2 worker | `logs/action_d{0..3}.log` | **运行中** |
| Model B (cognitive) | NPU 4,5,6,7 | 4 trainer × 2 worker | `logs/cognitive_d{4..7}.log` | **运行中** |

启动脚本：`scripts/launch_training.sh`
训练入口：`.venvA/bin/python -u src/train.py --mode {action|cognitive}`

实时状态：`reports/training_status.json`（由 `src/status.py` 生成）

## D. Checkpoint

输出路径：

```
checkpoints/qwen35_action_sft/shard_{0,1,2,3}/{ckpt-NNN,final}/
checkpoints/qwen35_astra_cogdistill/shard_{4,5,6,7}/{ckpt-NNN,final}/
```

每个 checkpoint 含 `adapter_model.safetensors`（约 264 MB）+ tokenizer。
**已实际验证可重新加载**（smoke 阶段：`PeftModel.from_pretrained` → 生成合法 JSON）。

## E. 对比实验

见 [comparison.md](comparison.md)。评测指标分两层：

1. **离线可测**（`src/evaluate.py`）：动作 JSON 合法率、命令准确率、phase 准确率、
   failure detection P/R/F1，按 5 个维度分别统计。
2. **闭环**（需 RoboDojo 仿真）：Success Rate / Partial Score / 五个维度独立成功率
   —— 当前 **Pending**，需接入 XPolicyLab 环境。

## F. 已知限制

1. **RoboDojo 闭环评测尚未接入**。需 XPolicyLab 仿真环境；本轮交付离线指标。
2. **训练样本受视频下载进度限制**（当前 15,965 可训练 / 46,363 可监督）。
3. **Qwen3.5-4B 不可用**，已换 Qwen3-VL-4B-Instruct（见 B 节说明）。
4. 留出集结果属**内部对照**，不得宣称为未污染的官方 RoboDojo 成绩。
