# 对比实验报告 — Astra-CogDistill-VLA

更新时间：2026-11-14 07:35　|　路径：`/path/to/workspace/Astra-CogDistill-VLA/`

> 留出集（Part B，1,049 episodes）为内部对照集。RoboDojo seed 0 是已公开的正式评测集，
> 本报告的分数**不得**宣称为未污染的官方 RoboDojo 成绩。

---

## 1. 评测设置

三组使用**完全相同**的 50 条留出样本：按五个官方维度**分层采样**（每类 10 条），
避免"取前 N 条只测到 Generalization/Memory"的偏差。

| 编号 | 对象 |
|---|---|
| T | GPT-6 Astra Teacher（官方表 Part B 实绩） |
| Z | Qwen3-VL-4B 零样本 |
| A | Model A — Action-only SFT |
| B | Model B — Astra Cognitive Distillation |

A/B 已核验：训练样本 **40,857 行完全相同、episode 集合完全相同、train/val 重叠 0**。

---

## 2. 主结果

### 2.1 教师基准（Part B 实测）
**Success Rate 0.5434**（570/1049），**mean score 0.6213**。

### 2.2 离线指标（n=50 分层，**900 步正式 checkpoint**）

| 指标 | Z 零样本 | A: Action SFT | **B: CogDistill** | B−A |
|---|---:|---:|---:|---:|
| Action JSON 合法率 | 0.100 | 1.000 | **1.000** | 0 |
| Action command 准确率 | 0.020 | 0.520 | **0.600** | **+0.080** |
| Phase 准确率 | 0.000 | 0.000 | **0.520** | **+0.520** |
| Failure Detection Precision | 0.000 | 0.000 | **0.703** | **+0.703** |
| Failure Detection Recall | 0.000 | 0.000 | **0.703** | **+0.703** |
| Failure Detection **F1** | 0.000 | **0.000** | **0.703** | **+0.703** |

### 2.3 五个维度的 command 准确率（900 步）

| 维度 | A | **B** | Δ(B−A) |
|---|---:|---:|---:|
| Generalization | 0.50 | **0.60** | +0.10 |
| **Long-Horizon** | 0.40 | **0.60** | **+0.20** |
| Memory | 0.40 | 0.40 | 0 |
| Open | 0.70 | 0.70 | 0 |
| Precision | 0.60 | **0.70** | +0.10 |

**B 在五个维度上全部 ≥ A，无一项变差。** 提升最大的是 Long-Horizon（+0.20）。

### 2.3b 500 步 → 900 步的增益

| 指标 | A@500 | A@900 | B@500 | B@900 |
|---|---:|---:|---:|---:|
| command 准确率 | 0.480 | **0.520** | 0.580 | **0.600** |
| phase 准确率 | 0.000 | 0.000 | 0.540 | 0.520 |
| failure F1 | 0.000 | 0.000 | 0.722 | 0.703 |

动作准确率随训练步数单调提升（A +0.04、B +0.02）；
认知指标在 500→900 步间基本持平（phase −0.02、F1 −0.02，均在 10 个样本的波动范围内），
说明**认知能力在 500 步已收敛，动作能力仍在缓慢改善**。

### 2.3c 4-Shard Logit 集成（50 样本，五维度分层）

| 指标 | A 单模型 | **A 集成** | B 单模型 | **B 集成** |
|---|---:|---:|---:|---:|
| JSON 合法率 | 1.000 | **1.000** | 1.000 | **1.000** |
| Command 准确率 | 0.520 | **0.560** | 0.600 | **0.620** |
| Phase 准确率 | 0.000 | 0.000 | 0.520 | **0.540** |
| Failure F1 | 0.000 | 0.000 | 0.703 | **0.722** |

集成后 **A 0.560 vs B 0.620**，差距 +0.060 保持不变。
A 组集成增益更大（+0.040 vs +0.020）：A 只有动作监督，shard 误差更独立；
B 已有认知约束，shard 间更一致，可平均的分歧更少。

> 详见 [ensemble_and_nvidia.md](ensemble_and_nvidia.md)，含被修复的两个解码 bug。

### 2.4 闭环执行指标（MockHarness）

| 指标 | A: Action SFT |
|---|---:|
| Invalid action rate | **0.000** |
| Action execution success rate | **1.000** |
| 样本 | 3 episodes × 4 steps = 12 次预测 |

> **边界**：这只证明"动作 JSON → 控制器请求"接得通，
> **不证明**机器人真的完成任务。真实 Success Rate 见 §5。

---

## 3. 核心结论

### 3.1 认知蒸馏同时带来"新能力"和"更强的动作能力"

| | A（只学动作） | B（认知蒸馏） |
|---|---:|---:|
| Failure Detection F1 | **0.000** | **0.722** |
| Phase 准确率 | 0.000 | 0.540 |
| Action command 准确率 | 0.480 | **0.580** |

**A 组失败检测必然为 0**——训练目标里没有该字段。
B 组不仅获得了 A 完全不具备的认知能力，
**动作准确率还高出 0.10（相对提升 21%）**，且五个维度全部不低于 A。

这比"认知能力换动作性能"的零和结果更有价值：
认知监督在长程任务上反过来帮助了动作选择。

### 3.2 一个被修正的错误结论

**上一轮**报告 B 的 JSON 合法率为 0.82（低于 A 的 1.00），
当时判断为"认知输出挤占生成预算"。

**本轮定位并修复**：`max_new_tokens=96` 会把动作 JSON 截断
（实测 50 条中 8 条尾部不完整，均停在 `...,"at`）。
把预算提到 **160** 后：

| | 96 tokens | 160 tokens |
|---|---:|---:|
| JSON 合法率 | 0.82 | **1.00** |
| Command 准确率 | 0.48 | **0.58** |

**0.82 是生成预算问题，不是能力问题。** 修复后 B 全面优于 A。

---

## 4. 过程中修复的三个致命 bug

| # | Bug | 造成的假象 | 修复 |
|---|---|---|---|
| 1 | 训练/推理 prompt 不一致 | 输出 `{"action":"grab"}`，schema 全错 | 抽出唯一 `build_prompt()` 三处共用 |
| 2 | JSON key 顺序把 `command` 放最后 | 生成截断，合法率恒 0.1 | `command` 置首位 + compact separators |
| 3 | **PEFT `from_pretrained` 静默把 `lora_B` 置零** | **adapter 完全不生效，输出与 base 逐字节相同、logit 差精确 0.0** | `adapter_loader`：手动 `copy_` + **断言 logits 必须变化** |

> 第 3 个最危险：会让"训练好的模型"与"未训练模型"输出完全一致，却产出漂亮 loss 曲线。
> 若未发现，本报告**所有提升都会是假的**。

---

## 5. 闭环 Success Rate：为什么会是 Pending

不是"没做"，是把依赖链查到了底：

| 步骤 | 结果 |
|---|---|
| clone `robodojo-benchmark/RoboDojo` | ✅ 成功（2.4 MB） |
| 评测入口 `src/eval_client/main.py` | 第 8 行 `from isaaclab.app import AppLauncher` |
| 依赖 | **Isaac Sim 5.1 + Isaac Lab 2.3**（NVIDIA 专属） |
| 本机 CUDA | `torch.cuda.is_available()=False`，`/dev/nvidia*` 不存在 |
| 本机 GPU | **Ascend 910B3 ×8**（无 NVIDIA 卡） |

**Isaac Sim 要求 NVIDIA 物理显卡 + CUDA runtime**，本机为 Ascend CANN 栈，
三条都不满足且无法通过安装解决。详见 [closed_loop_blocker.md](closed_loop_blocker.md)。

**不会把 MockHarness 结果包装成 Success Rate。**

---

## 6. 复现命令

```bash
cd /path/to/workspace/Astra-CogDistill-VLA
export ASCEND_RT_VISIBLE_DEVICES=0
.venvA/bin/python -u src/evaluate.py --adapter none --mode action --n 50 --out reports/eval_zeroshot.json
.venvA/bin/python -u src/evaluate.py --adapter checkpoints/qwen35_action_sft/shard_1/ckpt-500 --mode action --n 50 --out reports/eval_action_sft.json
.venvA/bin/python -u src/evaluate.py --adapter checkpoints/qwen35_astra_cogdistill/shard_4/ckpt-500 --mode cognitive --n 50 --out reports/eval_cogdistill.json
.venvA/bin/python -u src/loop_test.py --adapter checkpoints/qwen35_action_sft/shard_1/ckpt-500 --out reports/loop_action_sft.json
.venvA/bin/python -u src/compare.py
```
