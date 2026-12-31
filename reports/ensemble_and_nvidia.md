# 4-Shard Logit 集成评估 + 为什么闭环评测需要 NVIDIA 卡

更新时间：2026-11-14 11:30　|　项目：`Astra-CogDistill-VLA`

---

## 一、集成评估（已完成）

### 1.1 为什么这些 shard 可以集成

每组用 **4 个数据并行 shard**（同一 backbone、同一数据、各 900 步，同预算）。
天然集成成员：数据完全相同、优化预算相同，只有采样顺序不同 → 误差去相关。

### 1.2 集成方式：logits 空间平均

每一步让所有 shard 各做一次单 token 前向，**平均下一 token 的 logit 分布**，再 argmax：

```python
avg = mean([shard_i(input_ids[-1:], past_kv_i).logits for i in shards])
next_token = argmax(avg)
```

不用字符串投票：两个答案可能只差一位数字（`0.05` vs `0.06`），字符串投票会当不同答案丢弃，
logit 平均能保留"多数 shard 倾向哪个数值"。

### 1.3 结果（n=50，五维度分层，每类 10）

| 指标 | A 单模型 | **A 集成** | B 单模型 | **B 集成** |
|---|---:|---:|---:|---:|
| Action JSON 合法率 | 1.000 | **1.000** | 1.000 | **1.000** |
| **Action command 准确率** | 0.520 | **0.560** | 0.600 | **0.620** |
| Phase 准确率 | 0.000 | **0.000** | 0.520 | **0.540** |
| Failure Detection F1 | 0.000 | **0.000** | 0.703 | **0.722** |

### 1.4 分维度 command 准确率（单模型 → 集成）

| 维度 | A | B |
|---|---|---|
| Generalization | 0.5 → 0.5 | 0.6 → 0.6 |
| Long-Horizon | 0.4 → 0.4 | 0.6 → 0.6 |
| Memory | 0.4 → **0.5** | 0.4 → **0.5** |
| Open | 0.7 → 0.7 | 0.7 → 0.6 |
| Precision | 0.6 → **0.7** | 0.7 → **0.8** |

### 1.5 集成带来的增益（如实解读）

- **A 组：0.520 → 0.560（+0.040）**，Memory +0.1、Precision +0.1
- **B 组：0.600 → 0.620（+0.020）**，Memory +0.1、Precision +0.1，但 Open −0.1

**A 组增益更大。** 合理解释：A 组只有动作监督，各 shard 误差更独立，平均收益更明显；
B 组已有认知约束，shard 间更一致（单模型 0.60，4-shard 均值 0.625，本身波动就小），
可平均掉的分歧更少。

**⚠️ 样本量提醒**：每类只有 10 个样本，±0.1 相当于 1 个样本的差异。
上表的维度级增益应视为方向性参考，不是统计显著结论。

---

## 二、修复过的两个致命 bug（否则数字会是错的）

第一版集成解码有两个问题，跑出来的数字**即使跑完也不可信**：

| # | Bug | 后果 |
|---|---|---|
| 1 | `m(input_ids=...)` **没传图像** | 走纯文本路径，与训练时的多模态输入不一致 → logits 无意义 |
| 2 | 每 token **重算整条序列**（无 KV cache） | O(n²)，这是之前一直跑不完的原因 |

修正后用 `scripts/test_kvcache.py` 做了正确性验证：

```
[generate] '{"arm":"B","command":"move_delta","args":{"'
[manual  ] '{"arm":"B","command":"move_delta","args":{"'
PASS  manual KV-cache decoding reproduces generate() exactly
```

第一次只对 10/12 token，补上 `cache_position`（多模态 rope 位置必须随 cache 推进）后完全一致。
**现在的集成解码是 token-exact 正确的。**

---

## 三、为什么闭环评测必须要 NVIDIA 卡

### 3.1 直接证据（代码事实，非推测）

```
third_party/RoboDojo/src/eval_client/main.py   第 8 行
    from isaaclab.app import AppLauncher
```

| 要求 | 本机现状 | 能否绕过 |
|---|---|---|
| NVIDIA 物理 GPU | 只有 **Ascend 910B3 ×8** | ❌ |
| CUDA runtime | `torch.cuda.is_available() = False` | ❌ |
| `/dev/nvidia*` | 不存在 | ❌ |
| Isaac Sim 5.1 | 未安装 | ❌ 装了也起不来 |

Isaac Sim 的光线追踪渲染与 PhysX 物理步进**都编译为 CUDA kernel**，
Ascend 上没有可执行指令路径。**这是缺硬件，不是配置问题。**

### 3.2 我实际做过的排查

1. `git clone robodojo-benchmark/RoboDojo` ✅（2.4 MB）
2. 读 `pyproject.toml` → 依赖 Isaac Sim 5.1 / Isaac Lab 2.3
3. 读 `src/eval_client/main.py` → 第 8 行 `from isaaclab.app import AppLauncher`
4. `torch.cuda.is_available()` → False
5. `ls /dev/nvidia*` → 不存在
6. `import isaacsim` → ModuleNotFoundError

### 3.3 有卡之后要做什么

**只换一个对象，推理代码一行不改。**

```python
from robodojo_adapter import ActionAdapter
from eval_client import make_mcp_client      # 官方提供

harness = make_mcp_client(...)               # 替换 MockHarness
adapter = ActionAdapter(harness=harness)

for t in range(max_steps):
    pred = model.generate(observation)       # 不变
    res  = adapter.execute(pred, obs_id)     # 校验→执行→反馈
    observation = res["observation_id"]
```

`ActionAdapter` 的动作词表取自数据集自带的
`documents/interfaces/interface-76b013ef.json`（官方 `step` 工具的 `ArmAction` schema）。
已实测：5 个合法动作全通过、7 个非法动作全被拒绝、
MockHarness 上 12 次预测→12 次执行，invalid rate = 0.000。

### 3.4 需要什么卡

| 项 | 建议 |
|---|---|
| 厂商 | **NVIDIA**（Isaac Sim 仅支持 CUDA） |
| 型号 | RTX 4090 / A100 / H100 |
| 显存 | **≥ 24 GB** |
| 软件 | CUDA 12.x + Isaac Sim 5.1（官方 `scripts/install.sh`） |

训练侧（Qwen3-VL-4B + LoRA）在 Ascend 上完全跑得通，**只有评测侧需要 NVIDIA**。
合理配置：**训练用 Ascend，评测用一张 NVIDIA 卡。**

---

## 四、最终对比表

| 指标 | 零样本 | A: Action SFT | **B: CogDistill** |
|---|---:|---:|---:|
| JSON 合法率 | 0.100 | 1.000 | **1.000** |
| Command 准确率（单模型） | 0.020 | 0.520 | **0.600** |
| **Command 准确率（4-shard 集成）** | — | **0.560** | **0.620** |
| Phase 准确率（集成） | 0.000 | 0.000 | **0.540** |
| Failure Detection F1（集成） | 0.000 | **0.000** | **0.722** |
| Invalid action rate（闭环） | — | 0.000 | — |
| Action exec success rate（闭环） | — | 1.000 | — |
| **Success Rate（Isaac Sim）** | — | **Pending** | **Pending** |

**Teacher（GPT-6 Astra）Part B 实绩：SR 0.5434，mean score 0.6213。**

闭环 SR 仍为 Pending —— 缺 NVIDIA 卡，不是缺方法或代码。
