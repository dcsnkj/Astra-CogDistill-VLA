# Astra-CogDistill-VLA 训练方式完整说明
更新时间：2026-11-14
路径：`/path/to/workspace/Astra-CogDistill-VLA/`
---
## 0. 一句话概括
用 **GPT-6 Astra 的 69,986 次工具调用**造动作标签、**8,828 条公开消息**造推理标签，
在 **Qwen3-VL-4B 的语言塔**上挂 LoRA（1.47% 参数），
按 **Part A / Part B 严格隔离**训练三个变体，用**五维度分层 50 样本**在留出集上测离线指标。
---
## 1. 数据来源
### 1.1 原始数据
**Agent-as-Policy RoboDojo** — GPT-6 Astra 在 Codex（high effort）中的 seed 0 正式评测轨迹。
| 原始资产 | 数量 | 用途 |
|---|---:|---|
| episodes（Parquet 主表） | 2,100 | 任务指令、结果、元数据 |
| trace 事件流 `.jsonl.gz` | 2,106 | 决策、工具调用、结果 |
| **MCP 工具调用** | **69,986** | 动作标签 |
| **agent_message** | **8,828** | 推理标签 |
| 三视角视频 | 6,300 个 mp4 | 视觉输入 |
| 预抽帧（336×336 JPEG） | 71,403 张 | 训练直接读缓存 |
| 模型输入图像 key | 108,987 | 视觉证据 |
**官方工具接口**（`documents/interfaces/interface-76b013ef.json`）：
`goal / observe / measure / step / run / action_status / assess`
### 1.2 从轨迹到 step 级样本
**解析链**：
```
trace 事件流 (.jsonl.gz)
  └─ item.completed
       ├─ agent_message  → teacher_message（推理文本）
       └─ mcp_tool_call  → tool / arguments / result / ok
```
每一步 = 一次工具调用 = 一个决策样本。
**动作 DSL 解析**（`src/action_parser.py`）：
```
输入: "L ee .19090,-.08571,.045 down13.438 plan obs"
输出: {"command":"move_ee", "arm":"L",
       "args":{"position":[0.1909,-0.08571,0.045],
               "rotation":{"down_deg":13.438}, "mode":"plan"},
       "intent":"observe"}
```
支持的语法元素：
| 元素 | 形式 |
|---|---|
| arm 前缀 | `L` / `R` / `B` |
| 绝对位姿 | `ee x,y,z [down<deg>] [tilt<a,b>] [plan\|linear]` |
| 相对位移 | `d dx,dy,dz` |
| 夹爪 | `open` / `close` / `width <mm>` |
| 其他 | `home` / `hold` / `joints j0..j5` |
| 标签偏移 | `label+dx,dy,dz`（如 `lc+0,0,.04`） |
| intent | `obs/grasp/transfer/contact/retreat/place/manipulate` |
**解析率 92.13%**（113,664 / 123,370）。未解析的**不进 loss**，不猜测、不补零。
### 1.3 三类标签及其判定规则
#### 动作标签（Action）
来源：`run` / `step` 的 `arguments`。
输出结构（`command` **必须放首位**，否则截断后不可解析）：
```json
{"command":"move_delta","arm":"B","args":{"dpos":[0,0,0.1]},"intent":"retreat"}
```
`command` ∈ `move_ee / move_delta / move_joints / home / gripper / hold`
#### 认知标签（Cognition）
```json
{"phase":"contact","failure_detected":true,
 "failure_type":"grasp_contact_failure","correction":"move_ee"}
```
| 字段 | 判定规则 |
|---|---|
| `phase` | 由动作的 `intent` 映射，**不是猜的** |
| `failure_detected` | **仅**在 `ok=false` / 子步 `ok=false` / `stopped` 非空时为 true |
| `failure_type` | 对失败证据文本做模式匹配 |
| `correction` | 失败后第一个非失败动作的 `command` |
**phase ← intent 映射表**：
| intent | phase |
|---|---|
| observe / measure | perception |
| retreat | recovery |
| grasp / contact | contact |
| place | release |
| transfer | transport |
| manipulate | manipulation |
| home / hold | verification |
10 个 phase 类别：`perception / planning / approach / contact / manipulation /
transport / release / verification / recovery / complete`
10 个 failure_type：`none / object_misidentification / spatial_geometric_error /
reachability_collision / grasp_contact_failure / trajectory_execution_failure /
task_sequencing_error / tool_interface_error / visual_occlusion / other_unknown`
#### 推理标签（Reasoning，第 3 组）
来源：`agent_message`。按因果连接词切分：
```
"The mugs shifted during the turn, so I'm correcting their handle angles."
        ↓
observed = "The mugs shifted during the turn"
why      = "The mugs shifted during the turn"
plan     = "I'm correcting their handle angles"
```
解析规则（`src/build_reasoning.py`）：
- `^(?P<ev>.+?)[,;]?\s*\b(?:so|therefore|thus|which means)\b\s*(?P<int>.+)$`
- `^(?:because|since)\s+(?P<ev>.+?)[,;]\s*(?P<int>.+)$`
- `^(?P<int>.+?)\s+because\s+(?P<ev>.+)$`
解析不出因果结构的消息，整条作为 `intent`，**不编造 observed/why**。
### 1.4 数据的硬性边界（必须遵守）
| 边界 | 说明 |
|---|---|
| **无内部 CoT** | 官方原文：`reasoning encrypted, empty summaries`。蒸馏的是**对外消息**，不是隐藏推理 |
| **不从结局反推** | `outcome=fail` **不代表**这条轨迹每个动作都错。失败标签只由工具返回触发 |
| **不伪造未完成调用** | `ok=null`（episode 结束时仍在运行）标 uncertain，不算成功也不算失败 |
| **动作是离散工具调用** | 不是高频连续控制量。关节向量是**执行后状态**，不能当命令标签 |
| **trace 用完整版** | Parquet 的 `output` 被截断到 2,000 字符，必须读 `trace_url` 的完整 JSONL |
### 1.5 数据规模与分区
| 项 | 全量 | **Part A（训练）** | **Part B（测试）** |
|---|---:|---:|---:|
| episodes | 2,100 | **1,047** | **1,044** |
| step 样本（可监督） | 46,363 | **23,412** | 22,951 |
| 失败样本 | 16,346 | — | — |
| 纠正样本 | 9,479 | — | — |
| **reasoning 样本** | **8,778** | **4,385** | 4,393 |
| reasoning 中失败后样本 | 1,522 | — | — |
**分区是预先建好且平衡的**：A/B 成功率均为 **0.5434**（570/1049），五维度对齐：
| 维度 | A | B |
|---|---:|---:|
| Generalization | 300 | 300 |
| Long-Horizon | 199 | 199 |
| Memory | 150 | 150 |
| Open | 200 | 200 |
| Precision | 200 | 200 |
**隔离机制**（`src/dataset.py`）：
```python
if split_partition:
    want = set(split_partition)
    rows = [r for r in rows if r.get("split") in want]
```
- `train.py` → 硬编码 `split_partition=["A"]`
- `evaluate.py` → 硬编码 `split_partition=["B"]`
- 实测 **episode 交集 = 0**
> ⚠️ **踩过的坑**：早期版本漏了这个过滤，训练集混入 20,186 条 B 样本，
> 导致所有数字作废、重训一遍。现在每次训练前都必须验证 `set(splits)=={'A'}`。
---
## 2. 模型架构
### 2.1 Backbone
**Qwen3-VL-4B-Instruct**
- 4.44B 参数，36 层，hidden 2560
- 原生多模态（3 视角图像输入）
> **为什么不是 Qwen3.5-4B**：其 `qwen3_5` 架构**尚未进入 transformers 任何 release**，
> 只有 main 分支支持，而 main 要求 `huggingface-hub>=1.31` → `httpx2` 依赖链，
> 与本机 torch_npu（torch 2.7.1 + safetensors 0.4.5）冲突。
> 手动移植 `qwen3_5` 模块也因 `PreTrainedConfig` API 变更失败。
> 改用同代同量级的 Qwen3-VL，**三组共用同一 backbone**，对比公平性不受影响。
### 2.2 微调方式：LoRA（只挂语言塔）
```python
target_modules = [n for n in model.named_modules()
                  if ".language_model." in n
                  and n.endswith(("q_proj","k_proj","v_proj","o_proj",
                                  "gate_proj","up_proj","down_proj"))]
# 共 252 个模块
LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
           task_type="CAUSAL_LM")
```
| 项 | 值 |
|---|---|
| 可训练参数 | **66.06 M / 4.50 B = 1.47%** |
| 视觉塔 | **冻结** |
| 精度 | BF16 |
| gradient checkpointing | 开 |
**为什么冻结视觉塔**：保证三组看到完全相同的视觉特征，差异只能来自认知/推理监督。
### 2.3 输入构造
每个样本：
```
[3 张图: head / left_wrist / right_wrist  (336×336)]
[prompt]:
    Task: <instruction>
    Recent tool calls (oldest first): <最近 3 次调用>
    Schema: {"arm":"L|R|B","command":"move_ee|move_delta|gripper|home|hold|move_joints",
             "args":{...},"intent":"obs|grasp|transfer|contact|retreat|place|manipulate"}
    Emit exactly one action JSON for the next robot move.
```
**关键约束**：prompt 在**训练 / 评测 / 验证三处完全一致**，同一个 `build_prompt()`。
早期不一致过，模型学到了训练时不存在的分布，输出全是无效 JSON。
**图像来源**：预抽帧缓存 `data/frame_cache/<episode>/<frame_index>_<cam>.jpg`。
`frame_index` 用工具返回的 `steps_used`，**不是最终帧，不是未来帧**。
### 2.4 三种输出模式
**Model A — action-only**
```json
{"command":"move_delta","arm":"B","args":{"dpos":[0,0,0.1]},"intent":"retreat"}
```
**Model B — cognitive**
```json
{"phase":"contact","failure_detected":true,"failure_type":"grasp_contact_failure","correction":"move_ee"}
{"command":"move_ee","arm":"L","args":{"position":[0.19,-0.086,0.045]},"intent":"observe"}
```
**Reasoning（第 3 组）**
```json
{"phase":"recovery","failure_detected":true,"failure_type":"grasp_contact_failure",
 "correction":"move_ee",
 "observed":"The mugs shifted during the turn",
 "why":"The mugs shifted during the turn",
 "plan":"I am correcting their handle angles"}
{"command":"move_ee","arm":"L","args":{"position":[0.19,-0.086,0.045]},"intent":"observe"}
```
---
## 3. 训练
### 3.1 Loss：加权 token 交叉熵
只在 **assistant span** 上计算，按**字段位置**加权（不是整体缩放）：
```python
logits = out.logits[:, :-1].float()
tgt    = labels[:, 1:]
ww     = weights[:, 1:]          # 每个 token 的字段权重
lp     = log_softmax(logits, dim=-1)
nll    = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
mask   = (tgt != -100).float()   # -100 是 ignore_index
loss = (nll * ww * mask).sum() / (ww * mask).sum()
```
**字段权重**：
| 模式 | λ_action | λ_cog | 说明 |
|---|---:|---:|---|
| `action` | 1.0 | 0 | 只学动作 |
| `cognitive` | 1.0 | **1.7** | 认知块权重高于动作 |
| `reasoning` | 1.0 | **0.5** | 推理要写更多字，权重必须更低 |
**为什么 reasoning 用 0.5**：reasoning 输出含 observed/why/plan 三段文本，
若沿用 1.7 会压过动作学习，导致动作准确率下降。
### 3.2 训练超参
| 项 | 值 |
|---|---|
| Optimizer | AdamW |
| LoRA LR | 1e-4 |
| Weight decay | 0.01 |
| Warmup | 3% |
| Scheduler | Cosine |
| Grad clip | 1.0 |
| micro-batch | 4 |
| grad accumulation | 4 |
| **有效 batch** | **16** |
| max_steps | 900 |
| save_steps | 100 |
| log_steps | 20 |
| max_len | 1024（action/cognitive）/ **1152**（reasoning） |
| img_size | 336 |
### 3.3 并行方式：8 卡独立进程
**不是 DDP，是 8 个独立训练进程各训一份**：
```
Model A (action)   : NPU 0, 1, 2, 3  →  shard_0..3
Model B (cognitive): NPU 4, 5, 6, 7  →  shard_4..7
```
每个 shard 是**完整可用的模型**，只是数据采样顺序不同。两个好处：
1. **天然集成**（4 个 shard 可以 logit 平均）
2. 单卡 OOM 风险低
**实测速度**：约 6 秒/步（bs=4, accum=4，8 卡并行时），900 步约 1.5 小时。
### 3.4 训练脚本
```bash
# Model A
for d in 0 1 2 3; do
  ASCEND_RT_VISIBLE_DEVICES=$d .venvA/bin/python -u src/train.py \
    --mode action --out checkpoints/qwen35_action_sft/shard_${d} \
    --bs 4 --accum 4 --max-steps 900 --save-steps 100 --log-steps 20 \
    --workers 0 --img-size 336 --max-len 1024 --lr_lora 1e-4 \
    --frame-cache data/frame_cache > logs/action_d${d}.log 2>&1 &
done
# Model B
for d in 4 5 6 7; do
  ASCEND_RT_VISIBLE_DEVICES=$d .venvA/bin/python -u src/train.py \
    --mode cognitive --out checkpoints/qwen35_astra_cogdistill/shard_${d} \
    --bs 4 --accum 4 --max-steps 900 --save-steps 100 --log-steps 20 \
    --workers 0 --img-size 336 --max-len 1024 --lr_lora 1e-4 \
    --frame-cache data/frame_cache > logs/cognitive_d${d}.log 2>&1 &
done
# Reasoning（第 3 组）
for d in 0 1 2 3; do
  ASCEND_RT_VISIBLE_DEVICES=$d .venvA/bin/python -u src/train.py \
    --mode reasoning --out checkpoints/qwen35_astra_reasoning/shard_${d} \
    --bs 4 --accum 4 --max-steps 900 --save-steps 100 --log-steps 20 \
    --workers 0 --img-size 336 --max-len 1152 --lr_lora 1e-4 \
    --lam-reason 0.5 --frame-cache data/frame_cache > logs/reasoning_d${d}.log 2>&1 &
done
```
### 3.5 Checkpoint 保存
**只存 LoRA adapter**，不存完整模型：
```python
sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
save_file(sd, f"{path}/adapter_model.safetensors")
```
每个 checkpoint **264 MB**（11 个文件：adapter + tokenizer）。
> **为什么不用 `save_pretrained`**：在 NPU 上它要 staging 4.4B 基座权重，
> 会卡死整个训练循环。改存 adapter state_dict 是秒级。
---
## 4. 测试
### 4.1 评测对象
| 组 | 说明 |
|---|---|
| **Zero** | Qwen3-VL-4B 原始权重，不微调 |
| **A** | Action-only SFT |
| **B** | Cognitive + Action SFT |
| **Reasoning** | Cognitive + Reasoning + Action SFT |
全部用 **Part B**（21,305 样本），**从未参与训练**。
### 4.2 采样方式：五维度分层
```
Generalization 10 / Long-Horizon 10 / Memory 10 / Open 10 / Precision 10
= 共 50 条
```
> 早前取前 N 条，只覆盖 Generalization/Memory 两个维度，已修正为分层采样。
### 4.3 指标定义
| 指标 | 定义 | 衡量什么 |
|---|---|---|
| **JSON 合法率** | 输出可解析为合法动作 JSON 的比例 | 格式可靠性 |
| **Command 准确率** | `command` 字段与教师一致的比例 | 动作选择能力 |
| **Phase 准确率** | 预测 phase == 真实 phase | 阶段推理 |
| **Failure Precision** | 判失败且真失败 / 判失败 | 失败检测准确性 |
| **Failure Recall** | 判失败且真失败 / 真失败 | 失败检测覆盖 |
| **Failure F1** | P/R 调和平均 | 失败检测综合 |
### 4.4 评测流程
```
Part B 样本
  → 取该 step 对应的 3 视角缓存帧
  → build_prompt（与训练完全相同的 prompt）
  → model.generate(max_new_tokens=160 cognitive / 64 action)
  → 解析输出（容错：递归查找含 command 的对象）
  → 对比真值 → 累计指标
```
**生成预算**（踩过坑）：
| 模式 | max_new_tokens | 说明 |
|---|---:|---|
| action | 64 | 单段 JSON |
| cognitive | **160** | 两段 JSON，96 会截断（合法率从 1.0 掉到 0.82） |
### 4.5 强制断言：adapter 必须真的生效
评测前比对「挂 adapter 后」与「base」的 logits：
```python
d = float((l0 - l1).abs().max())
if d < 1e-4:
    raise RuntimeError("adapter produced no change in logits — "
                       "refusing to evaluate a model that is effectively the base")
```
> **为什么加这个**：PEFT 的 `from_pretrained` 在 transformers 4.57 上会**静默把
> `lora_B` 置零**，导致 adapter 完全不生效、输出与 base 逐字节相同，
> 但 loss 曲线依然很漂亮。实测真实 checkpoint 的 `logit max|diff|` 为 11–13。
### 4.6 集成评估（logit 空间平均）
4 个 shard 做**概率空间**平均，不是字符串投票：
```python
# 每步：所有 shard 各跑一次单 token 前向，平均下一 token 的 logit 分布
avg = mean([shard_i(input_ids[-1:], past_kv_i).logits for i in shards])
next_token = argmax(avg)
```
**关键实现**：
- 用 KV cache 逐步解码（不是每 token 重算整条序列）
- 必须正确推进 `cache_position`，否则多模态 rope 位置错乱
- 已用 `scripts/test_kvcache.py` 验证与 `generate()` **token-exact 一致**
**为什么不用字符串投票**：两个答案可能只差一位数字（`0.05` vs `0.06`），
字符串投票会当不同答案丢弃，logit 平均能保留「多数 shard 倾向哪个数值」。
### 4.7 闭环 Success Rate（Pending）
**当前未做**，卡在硬件：
```
third_party/RoboDojo/src/eval_client/main.py  第 8 行
    from isaaclab.app import AppLauncher
```
| 要求 | 本机 | 能否绕过 |
|---|---|---|
| NVIDIA GPU | 只有 Ascend 910B3 ×8 | ❌ |
| CUDA runtime | `torch.cuda.is_available() = False` | ❌ |
| `/dev/nvidia*` | 不存在 | ❌ |
**Isaac Sim 光线追踪与 PhysX 都编译成 CUDA kernel**，Ascend 无执行路径。
**拿到 NVIDIA 卡后**（≥24GB，RTX 4090/A100/H100）只改一个对象：
```python
# 现在
from robodojo_adapter import ActionAdapter, MockHarness
harness = MockHarness()
# 换成官方
from eval_client import make_mcp_client
harness = make_mcp_client(...)
# 下面完全不变
adapter = ActionAdapter(harness=harness)
for t in range(max_steps):
    pred = model.generate(observation)
    res  = adapter.execute(pred, observation_id)
    observation = res["observation_id"]
```
**闭环执行是单步的**：一次只执行一个原子动作，拿反馈再规划。
官方 `step` 工具的 `ArmAction` schema 已对齐（`command/args/intent` 一一对应）。
---
## 5. 当前实验状态
### 5.1 训练完成情况
| 组 | shard | 状态 | 最终 loss |
|---|---|---|---|
| **A: Action-only** | 0 | ✅ 900 步 | 0.3437 |
| | 1 | ✅ 900 步 | 0.3318 |
| | 2 | ✅ 900 步 | 0.3379 |
| | 3 | ✅ 900 步 | 0.3423 |
| **B: CogDistill** | 4 | ✅ 900 步 | 0.2254 |
| | 5 | ✅ 900 步 | 0.2045 |
| | 6 | ✅ 900 步 | 0.2123 |
| | 7 | ⏳ 重训中（step 300，loss 0.230） | — |
**7 个 `final` checkpoint 已落盘**，各 268MB。
> B 组 loss 显著低于 A 组（0.21 vs 0.34），因为它的监督 token 更多（多了认知块）。
### 5.2 已完成 vs 未完成
| 项 | 状态 |
|---|---|
| 数据构造（step + reasoning） | ✅ 68,728 + 8,778 |
| Part A/B 隔离 | ✅ episode 交集 = 0 |
| 基线训练（A/B） | ✅ 7/8，shard_7 在重训 |
| reasoning 数据 | ✅ 8,778 条 |
| **reasoning 训练** | ⏳ 待交付到 799c |
| **Part B 离线评测** | ❌ 需用干净 checkpoint 重跑 |
| **闭环 Success Rate** | ❌ 缺 NVIDIA GPU |
### 5.3 必须知道的边界
1. **旧数字作废**：上一批训练混入了 Part B，那批 A/B 对比不可信，需用干净 checkpoint 重评。
2. **所有指标都是离线 step 级**：`command 准确率` 衡量「猜对教师用哪个命令」，
   **不等于**「机器人完成任务」。
3. **样本量 50**：每维度仅 10 条，±0.1 相当于 1 个样本差异，维度级结论只能当方向性参考。
4. **reasoning 是稀疏监督**：训练集 23,412 样本中只有 **1,957 条**有真实 message 标签（约 10%），
   其余 step 只监督认知+动作，不编造理由。
---
## 6. 复现命令总览
```bash
cd /path/to/workspace/Astra-CogDistill-VLA
# 1) 建 step 级数据（trace → 动作/认知标签）
python3 src/build_dataset.py
python3 src/attach_instruction.py
# 2) 建 reasoning 数据（agent_message → observed/why/plan）
bash scripts/build_reasoning_batched.sh
# 3) 预抽帧（避免训练时逐帧解码打满 CPU）
.venvA/bin/python src/prefetch_frames.py --workers 48
# 4) 验证数据隔离（每次训练前必做）
#    期望：训练集 20600 全 A，测试集 21305 全 B，交集 0
# 5) 冒烟（3 步，确认能存出 checkpoint）
.venvA/bin/python src/train.py --mode reasoning --out checkpoints/_smoke \
  --bs 1 --accum 1 --max-steps 3 --save-steps 3 --log-steps 1 --workers 0 \
  --img-size 224 --max-len 1152 --lam-reason 0.5 --frame-cache data/frame_cache
# 6) 正式训练
bash scripts/train_action_sft.sh      # A 组，NPU 0-3
bash scripts/train_cognitive.sh       # B 组，NPU 4-7
# 7) 评测（Part B，五维度分层 50 样本）
.venvA/bin/python src/evaluate.py --adapter none --mode action --n 50 \
  --out reports/eval_zeroshot.json
.venvA/bin/python src/evaluate.py \
  --adapter checkpoints/qwen35_action_sft/shard_0/final --mode action --n 50 \
  --out reports/eval_action_sft.json
.venvA/bin/python src/evaluate.py \
  --adapter checkpoints/qwen35_astra_cogdistill/shard_4/final --mode cognitive --n 50 \
  --out reports/eval_cogdistill.json
# 8) 集成评估
.venvA/bin/python src/ensemble_eval2.py --arm action \
  --adapters checkpoints/qwen35_action_sft/shard_{0,1,2,3}/final \
  --mode action --n 50 --skip-single --out reports/eval_action_ensemble.json
# 9) 汇总
.venvA/bin/python src/compare.py
```
---
## 7. 目录结构
```
Astra-CogDistill-VLA/
├── configs/                    action_sft.yaml / cognitive_distill.yaml
├── data/
│   ├── raw/                    traces(2106) + videos(6300 mp4) + interface.json
│   ├── frame_cache/            71,403 张预抽帧
│   └── manifests/
│       ├── steps_enriched.jsonl    68,728 step 样本
│       └── reasoning.jsonl         8,778 reasoning 样本
├── src/
│   ├── trace_parser.py         trace 事件流 → step 记录
│   ├── action_parser.py        DSL 字符串 → 结构化动作（92.13%）
│   ├── label_builder.py        认知标签（failure 只由真实证据触发）
│   ├── build_dataset.py        组装 step manifest
│   ├── build_reasoning.py      agent_message → observed/why/plan
│   ├── prefetch_frames.py      预抽帧
│   ├── dataset.py              Dataset + build_prompt（三处共用）
│   ├── train.py                LoRA SFT（action/cognitive/reasoning）
│   ├── adapter_loader.py       手动注入 adapter + logits 断言
│   ├── evaluate.py             离线评测（Part B 分层）
│   ├── ensemble_eval2.py       logit 空间集成
│   ├── verify_ckpt.py          checkpoint 验收
│   └── compare.py              汇总对比表
├── adapters/robodojo_adapter.py  官方 ArmAction schema + 执行循环
├── scripts/                    smoke_test / train_* / evaluate / 数据构建
├── checkpoints/
│   ├── qwen35_action_sft/shard_{0..3}/
│   └── qwen35_astra_cogdistill/shard_{4..7}/
├── models/Qwen3-VL-4B-Instruct/
└── reports/                    data_audit / comparison / DELIVERY / ...
```
---
## 8. 与其他方案的关系（澄清）
| 方案 | 是否采用 | 原因 |
|---|---|---|
| **在 OpenVLA 上装载本模型** | ❌ | 架构不同。OpenVLA 是 Llama-2-7B + 离散化动作 token，我们的 LoRA 只能挂回 Qwen3-VL |
| **VLA 直接输出电机指令** | ❌ | 数据里没有高频连续控制量。关节向量是执行后状态，不能当命令标签 |
| **VLA 当 Agent 输出工具调用** | ✅ **采用** | 与官方 `step` 工具 schema 一一对应，可闭环执行 |
| **RL / GRPO** | ❌ | 本轮只做离线 SFT |
| **测试时在线更新** | ❌ | 评测时关闭所有训练 |