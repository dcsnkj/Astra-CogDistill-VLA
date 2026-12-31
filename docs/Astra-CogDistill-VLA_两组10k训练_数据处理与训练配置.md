# Astra-CogDistill-VLA：两组 10K 训练的数据处理、训练方法与配置

> 核对范围：ModelArts PB3 / 30T SFS 中的 Astra-CogDistill-VLA 工程、数据 manifest、训练脚本、实际运行日志和 OBS checkpoint 记录。
> 本文以实际训练日志作为运行事实来源；当当前 launcher 与运行日志不一致时，会明确标出，不把推测写成已确认事实。

## 1. 两组 10K 训练确认结果

上次完成的两个 10K 训练分别是 **Action SFT** 和 **Cognitive + Action Distillation**。两者都以 Qwen3-VL-4B-Instruct 为底座，对 Astra 在 RoboDojo 上的真实 Agent-as-Policy 交互轨迹做 LoRA 微调。它们不是把 Astra 的模型权重直接复制或合并进 Qwen。

| 组别 | 实验名称 | 训练目标 | 训练规模 | 完成状态 |
|---|---|---|---|---|
| A | astra_agent_sft_v2_qwen3vl4b_10k | 原始 assistant 文本 + 原生 MCP tool calls | 8 卡，10,000 optimizer steps，global batch 16 | 完成；final checkpoint 已上传 OBS |
| B | astra_agent_sft_v2_cog_16gpu | feedback / observed / why / plan + 原始 action | 16 卡（2 节点 × 8 卡），10,000 optimizer steps，global batch 16 | 完成；final checkpoint 已上传 OBS |

核心方法区别：

- **A：Action SFT。** 直接监督 Astra 在每个决策时刻实际发出的自然语言和 MCP 工具调用，让 Qwen 学习原生 agent/tool-use 行为。
- **B：Cognitive + Action。** 保留同样的原始 action 目标，在 action 前额外加入四类结构化监督：上一工具执行反馈、可见状态证据、当前决策原因、当前计划。
- B 组认知标签由 trace、tool receipt 和动作语义规则确定性生成；不是读取 Astra 隐藏 Chain-of-Thought，也不是 Astra logits 蒸馏。

**重要审计结论：两组都完成 10,000 steps，但 A 组存在 Dataset 与 DistributedSampler 重复分片的问题。两组当前并非严格等价的数据覆盖率对照。** 后文给出代码原因和正确修复方法。

## 2. 工程目录与关键文件

项目根目录：

/path/to/workspace/Astra-CogDistill-VLA/

### 2.1 数据目录

| 路径 | 作用 |
|---|---|
| data/raw/traces/ | Astra/Codex rollout 原始 trace |
| data/raw/views/ | 多视角图像 WebDataset 资源 |
| data/raw/views/metadata.csv | 图像 view key 元数据 |
| data/raw/interface.json | rollout 使用的真实 MCP tool schema |
| data/agent_sft_v2_A/episodes.jsonl | episode 级任务、split 和元信息 |
| data/agent_sft_v2_A/turns.jsonl | 逐决策 turn 训练记录 |
| data/agent_sft_v2_A/manifest.json | 数据统计、split、provenance |
| data/agent_sft_v2_A/view_tar_index.sqlite | view key 到图像数据的索引 |
| data/agent_sft_v2_A_cog/cognition.jsonl | 四类认知监督标签 |
| data/agent_sft_v2_A_cog/manifest_cog.json | 认知标签覆盖率和状态统计 |

### 2.2 关键脚本

| 文件 | 作用 |
|---|---|
| src/agent_trace_parser_v2.py | 将原始 rollout stream 解析成结构化事件 |
| src/build_agent_sft_v2.py | 从 Part A traces 构建 episode / turn 数据集 |
| src/agent_sft_v2_dataset.py | Action Dataset、历史上下文、assistant-only label mask |
| src/agent_sft_v2_train.py | Action SFT 训练入口 |
| src/build_agent_sft_v2_cog.py | 从真实 trace / receipt 生成认知标签 |
| src/agent_sft_v2_cog_dataset.py | 将认知块拼接到原始 action 目标，并生成分段 label span |
| src/agent_sft_v2_cog_train.py | Cognitive + Action 训练入口 |
| src/agent_sft_v2_obs.py | checkpoint 上传 OBS |

## 3. 数据来源、划分与处理流程

### 3.1 数据来源

数据来自 Agent-as-Policy/agent-as-policy-robodojo release 与工程中保存的 Astra rollout traces。manifest 记录的 teacher / rollout 信息：

- Teacher：gpt-6-astra via Codex，effort=high。
- Tool server：astra_control (MCP)。
- 工具接口包括 goal、observe、measure、step、run、action_status、assess。
- Teacher 的输出保留为公开 assistant message 和真实 MCP tool call arguments。
- 图像来自 rollout 实际返回的 view keys，并通过 views 元数据和图像索引加载。

训练监督基于真实执行轨迹，不用 episode 最终成功标签倒灌当前决策时刻的输入。

### 3.2 Part A 隔离与 train/val 划分

数据构建只读取官方 split 中的 Part A，不将 Part B 合入训练。

| 项目 | 数量 / 规则 |
|---|---:|
| Part A episodes | 1,049 |
| Train episodes | 997 |
| Validation episodes | 52 |
| Validation 比例 | 5% |
| 划分单位 | episode 级，不是 step/turn 级 |
| Val seed | 0 |
| Part B 混入数 | 0 |

验证集在 episode 级划分，可以避免同一个 episode 的一部分 turn 进入 train、另一部分 turn 进入 val 所造成的历史上下文泄漏。

### 3.3 从原始 trace 构建逐决策 turn

构建入口为 src/build_agent_sft_v2.py。处理逻辑如下：

1. 从官方 release table 读取 Part A episode 信息、任务 instruction 和 rollout 元信息。
2. 读取对应 episode 的原始 trace stream，并用 parser 还原 message、tool call、tool result 和错误事件。
3. 检查 launch observation 的图像 keys 是否能在 views/metadata.csv 中解析。
4. 遇到 assistant message 时暂存其文本；遇到状态为 issued 的 tool call 时暂存函数名和 arguments，等待工具结果。
5. 收到对应结果后，将本次 assistant 输出与 tool call 组成一个决策 turn。
6. turn 的 observation 对应当前决策时刻实际可见的图像；assistant_output 对应 teacher 当前发出的 message/tool call；tool_execution 保存该动作执行之后收到的 receipt。
7. 如果工具结果返回新图像，下一决策使用新图像；若没有新图像，则沿用先前可见图像，并记录 observation_turn_gap。
8. 对无效 JSON 参数、必需参数缺失、空输出、孤立 result、未完成调用等情况进行标记、排除或降级，写入 reconciliation / excluded 记录。

**关键因果边界：当前决策的 tool_execution 不能作为当前决策的输入。** 它是当前 tool call 的执行结果，只能从下一决策开始作为历史上下文或反馈使用。

### 3.4 Tier 质量过滤

每个 decision turn 按质量分层：

| Tier | 定义 | 本次 10K 训练 |
|---|---|---|
| tier1 | 当前决策 observation 的图像均可从 views 元数据解析，具备可验证多模态输入 | 使用 |
| tier2 | 没有可验证图像，但文本 / 工具信息仍可保留 | 不使用 |
| tier3 | receipt 未知、ok 缺失或不足以形成强监督等弱监督样本 | 不使用 |
| excluded | 参数无效、缺少必要参数、空 assistant 输出、trace/identity 异常等不可用样本 | 不使用 |

两组正式训练配置均采用 split_role=train、tiers=tier1。

### 3.5 数据量统计

从 data/agent_sft_v2_A/manifest.json 和逐 episode / turn 统计核对：

| 统计项 | 数量 |
|---|---:|
| Part A episodes | 1,049 |
| tier1 turns（train + val） | 34,633 |
| tier1 train turns | 32,681 |
| tier1 val turns | 1,952 |
| tier3 turns（train + val） | 599 |
| tier3 train turns | 572 |
| tier3 val turns | 27 |
| excluded turns | 595 |

因此，本次正式训练在正确的 train/tier1 过滤下，应有 **32,681 条 decision turns**。

认知标签 manifest 的 records=35,232，包含 train/val 与 tier1/tier3 的可标注 turn，不等于最终送入梯度的样本数。Cog 正式训练日志中的 samples=32,681 与 train/tier1 口径吻合。

## 4. Action SFT 的输入、目标与数据编码

### 4.1 训练样本粒度

AgentSFTv2Dataset 的定义是：**一个样本对应一个 agent decision turn**，不是一个完整 episode，也不是一个机器人底层控制 step。

### 4.2 模型输入结构

一个样本由以下部分构成：

1. System prompt：定义 agent 行为约束。
2. Tool schema：从 data/raw/interface.json 读取，使用实际 MCP 函数名、描述和参数 schema。
3. History：当前决策之前同一 episode 的交互历史。
4. Current observation：当前决策时刻可见的图像。
5. Task：episode 的自然语言任务指令。

历史上下文压缩规则：

- 最近 4 个决策 turn：按真实顺序保留 assistant message / tool call 及其匹配的 tool response。
- 更早的历史：压缩为 deterministic recap，包含 tool name、短参数摘要、receipt 状态以及少量原始文本。
- recap 最大长度：6,000 characters。
- 不为历史 recap 额外生成新的推理内容。
- 当前 turn 的 tool_execution 不进入当前输入。

### 4.3 图像处理

- 图像由 data/raw/views 和 view_tar_index.sqlite 加载。
- 每个 decision turn 最多保留 12 张图像。
- min_pixels=200704，约为 448 × 448。
- max_pixels=802816，约为 896 × 896。
- 每条 turn 实际图像数动态变化，不固定为单张。
- 图像缺失时采用严格检查，不允许把未解析图像静默当成有效视觉监督。

### 4.4 监督目标

目标是 teacher 在当前决策时刻真实发出的 assistant output：

- 可选 assistant 自然语言文本；
- 一个或多个原生 MCP tool calls；
- 每个 tool call 的函数名和 arguments。

这里没有将动作重写成自定义 fake action JSON。训练通过 Qwen3-VL chat template 和真实 MCP tools schema 编码，保留原生 function/tool-call 结构。

### 4.5 Label mask 与序列长度

- Prompt、历史和图像 token 不计算语言建模损失。
- 只对当前 assistant target span 计算 causal language-model cross entropy。
- Prefix 必须在包含图像的情况下编码，才能得到正确的 prompt token 长度；不能通过纯文本字符长度或不带图像的 token 长度估算边界。
- Collator 将 image-aware prefix tokens 与 target tokens 拼接，只把 assistant target 区间的 labels 从 -100 改为有效 token id。
- 最大序列长度为 8,192 tokens。
- 超长 micro-batch 不从右侧裁掉 target；代码通过 _TooLongError 跳过该 batch，并在训练日志累计 skipped_overlong。
- 两组最终 step 日志中的 skipped_overlong 均为 0。

## 5. Cognitive Distillation：四类监督标签生成

认知标签构建入口为 src/build_agent_sft_v2_cog.py。该脚本读取已经构建的 episodes.jsonl 和 turns.jsonl，按 episode / turn 顺序构建 cognition.jsonl。

每个 decision turn 增加四个文本监督块，固定排列在原始 assistant 输出之前：

~~~text
<feedback> ... </feedback>
<observed> ... </observed>
<why> ... </why>
<plan> ... </plan>
原始 teacher assistant text / native MCP tool calls
~~~

### 5.1 Feedback：前一工具调用的真实执行反馈

Feedback 根据当前决策之前最近一次工具调用的真实 receipt 分类：

- none：episode 第一个决策，没有先前工具执行。
- success：receipt 显示 ok=true，且没有 stop 或失败子步骤。
- failed：receipt 显示 ok=false，或存在失败子步骤。
- partial：部分子步骤成功、部分失败。
- stopped：executor 返回 stopped 信息，动作提前停止。
- unknown：没有可解析 receipt 或关键状态未知。

依据真实字段包括 ok、done、substeps、stopped.at、stopped.reason，以及左右臂的 outcome、reached、pos_err_mm、stop_reason 等。缺失状态不会被编造成成功或失败，unknown 必须保持 unknown。

### 5.2 Observed：当前可用的视觉 / 几何 / 机器人状态证据

Observed 不是任意语言描述，而是按证据优先级从模型当时可见的上下文提取：

1. 当前 teacher tool call arguments 中原本就包含的 evidence。
2. 最近可见 tool result 中 measure 返回的真实 xyz points。
3. tool result 中记录的机器人状态，例如左右臂 gripper、gap_mm、TCP 和 joints。
4. run 子步骤里可见的 reached / outcome / pos_err_mm 等执行反馈。
5. 只有图像而没有可描述状态时输出 UNKNOWN，不虚构物体坐标和机器人状态。

manifest 中的来源统计：

| 证据来源 | 记录数 |
|---|---:|
| images only / UNKNOWN | 4,854 |
| original teacher evidence | 15,109 |
| substep arms | 12,099 |
| measure points | 3,092 |
| arm state | 78 |
| 合计 | 35,232 |

### 5.3 Why：当前动作的依据

Why 根据前一 turn 的真实 receipt 和当前动作构造解释：

- 第一决策：根据任务目标和当前 observation 开始执行。
- 前一动作成功：说明已完成的子步骤，解释当前为何可以推进到下一个子目标。
- 前一动作 partial：明确指出部分执行成功、仍有失败部分需要解决。
- 前一动作 stopped：明确前一步提前停止，不能假定其已经完整执行。
- 前一动作 failed：引用实际失败证据解释为什么需要修正。
- 前一动作 unknown：不做成功/失败断言，采用保守解释。

Why 是由 trace 中的执行事实和当前动作语义通过规则模板生成，不是 Astra 隐藏 Chain-of-Thought 的逐 token 蒸馏。

### 5.4 Plan：目标、子目标、策略和成功条件

Plan 从 episode instruction 与当前 tool call 的真实 action steps 提取：

- Goal：episode 原始任务目标。
- Current subgoal：由动作步骤中的 verb 映射得到。
- Strategy：提取参与动作的手臂、动作顺序和命令步数。
- Success check：依据最后动作类型给出可验证条件，例如执行是否 reached、measure 是否返回请求点 xyz、assess 是否返回有证据的 agent_claim。

### 5.5 Cognition 标签统计与质量边界

cognition manifest 中：

- records=35,232。
- feedback 状态：none 1,048；success 27,219；stopped 2,615；failed 3,006；partial 1,340；unknown 4。
- block_order 为 feedback、observed、why、plan、action。
- 每个标签携带 source 和 evidence_ref，以便回溯对应 turn / receipt。
- 不使用 episode 最终成功分数反推当时状态。
- 图像不足、receipt 不明确时保留 UNKNOWN。
- Cog 正式训练仍通过 split_role=train 和 tier1 过滤，最终为 32,681 条样本。

## 6. 两组共同模型架构与训练超参数

两组均以同一 Qwen3-VL-4B-Instruct 为底座，采用 LoRA 训练，而非全参数微调。

| 配置项 | 实际配置 |
|---|---|
| Base model | Qwen3-VL-4B-Instruct |
| 模型参数总量 | 4,503,876,096 |
| Trainable parameters | 66,060,288 |
| Trainable ratio | 约 1.47% |
| Precision | BF16 |
| Attention implementation | eager |
| Gradient checkpointing | true |
| use_cache | false |
| Optimizer | AdamW |
| Betas | (0.9, 0.95) |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| Scheduler | cosine |
| Warmup | 300 optimizer steps |
| Gradient clipping | 1.0 |
| LoRA rank | 32 |
| LoRA alpha | 64 |
| LoRA dropout | 0.05 |
| LoRA bias | none |
| LoRA task type | CAUSAL_LM |
| LoRA target modules | q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj、down_proj |
| Max sequence length | 8,192 |
| Recent history turns | 4 |
| Max images per sample | 12 |
| Image min/max pixels | 200,704 / 802,816 |
| Total optimizer steps | 10,000 |

训练脚本会冻结 visual / vision 参数，再注入 LoRA。YAML 配置声明 LoRA scope 为 language model。正式 checkpoint 的 adapter_config 记录了上述七类 target modules。若要进一步严格证明视觉塔没有任何 LoRA tensor，应检查最终 adapter_model.safetensors 中的 tensor keys；仅凭 adapter_config 的 suffix 列表不足以单独证明该结论。

## 7. A 组：8 卡 Action SFT 的正式配置与结果

### 7.1 训练入口与启动脚本

训练入口：src/agent_sft_v2_train.py

启动链路：

- scripts/start_10k.sh
- scripts/run_10k_pb3.sh

主要命令参数：

~~~bash
torch.distributed.run --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port=39046 \
  -- src/agent_sft_v2_train.py \
  --data data/agent_sft_v2_A \
  --views-dir data/raw/views \
  --view-index data/agent_sft_v2_A/view_tar_index.sqlite \
  --interface data/raw/interface.json \
  --model models/Qwen3-VL-4B-Instruct \
  --out "$RUN/checkpoints" \
  --log "$RUN/logs/train.jsonl" \
  --obs-uri obs://<BUCKET>/astra_agent_sft_v2_qwen3vl4b_10k \
  --keep-local 0 \
  --micro-bs 1 --accum 2 \
  --total-steps 10000 --save-steps 2500 --log-steps 20 \
  --num-workers 3
~~~

### 7.2 A 组并行和训练参数

| 参数 | 配置 |
|---|---:|
| Nodes × NPUs | 1 × 8 |
| World size | 8 |
| Micro batch / NPU | 1 |
| Gradient accumulation | 2 |
| Global batch | 8 × 1 × 2 = 16 |
| Optimizer steps | 10,000 |
| Save interval | 2,500 |
| Log interval | 20 |
| DataLoader workers | 3 |
| Learning rate / WD | 5e-5 / 0.01 |
| Warmup | 300 |
| keep-local | 0，OBS-only |

### 7.3 A 组实际日志和 checkpoint

日志文件：

work_20261117/astra_agent_sft_v2_qwen3vl4b_10k/logs/train.jsonl

确认信息：

- start 事件记录 world=8、micro_bs=1、accum=2、global_batch=16。
- start 事件记录 trainable=66,060,288、total=4,503,876,096。
- 最后一轮训练完成 step=10,000。
- 完成耗时 elapsed_s=94,832.9，约 26.3 小时。
- step 10,000 的 loss 约 0.08925，LR=0，skipped_overlong=0。
- adapter 文件大小为 264,320,456 bytes。
- final OBS checkpoint：

obs://<BUCKET>/astra_agent_sft_v2_qwen3vl4b_10k/checkpoint-10000

- save 事件记录 obs_ok=true、obs_files=8、local=null。

注意：日志前部出现过一次 step 0 到 step 20 的短段，随后又出现 step 0 的 start 事件；最后一轮完成 step 10,000 并上传成功。日志能确认发生过重新从 step 0 开始的运行段，但不能仅凭现有记录断言最初短段的具体中断原因。

## 8. B 组：16 卡 Cognitive + Action Distillation 的正式配置与结果

### 8.1 训练入口和数据目录

训练入口：src/agent_sft_v2_cog_train.py

训练数据：

- Base action dataset：data/agent_sft_v2_A
- Cognition labels：data/agent_sft_v2_A_cog

### 8.2 Loss 设计

Cog 训练使用五类独立监督目标：

~~~text
L_total =
    L_action
  + lambda_feedback * L_feedback
  + lambda_observed * L_observed
  + lambda_why * L_why
  + lambda_plan * L_plan
~~~

实际运行日志记录四个 lambda 全部为 1.0。

每个 loss term 都在自身对应的监督 token span 内单独计算平均 cross entropy，再将五个 loss 加权求和。不是把五类 token 混在一起计算一个 pooled CE。Action span 仍覆盖原 teacher assistant 文本和原生 MCP tool-call tokens。

### 8.3 16 卡训练参数

实际运行的关键参数组合：

~~~bash
torch.distributed.run --nnodes=2 --nproc_per_node=8 --node_rank="$NODE" \
  --master_addr="$MASTER_ADDR" --master_port=39041 \
  -- src/agent_sft_v2_cog_train.py \
  --data data/agent_sft_v2_A \
  --cog-dir data/agent_sft_v2_A_cog \
  --views-dir data/raw/views \
  --view-index data/agent_sft_v2_A/view_tar_index.sqlite \
  --interface data/raw/interface.json \
  --model models/Qwen3-VL-4B-Instruct \
  --out "$RUN/checkpoints" \
  --log "$RUN/logs/train.jsonl" \
  --obs-uri obs://<BUCKET>/astra_agent_sft_v2_cog_16gpu \
  --keep-local 0 \
  --micro-bs 1 --accum 1 \
  --lr 5e-5 --wd 0.01 --warmup-steps 300 \
  --total-steps 10000 --save-steps 2500 --log-steps 20 \
  --smoke-steps 0 \
  --lambda-feedback 1.0 --lambda-observed 1.0 \
  --lambda-why 1.0 --lambda-plan 1.0 \
  --num-workers 2
~~~

| 参数 | 配置 / 日志确认 |
|---|---:|
| Nodes × NPUs | 2 × 8 |
| World size | 16 |
| Micro batch / NPU | 1 |
| Gradient accumulation | 1 |
| Global batch | 16 × 1 × 1 = 16 |
| Optimizer steps | 10,000 |
| Save interval | 2,500 |
| Log interval | 20 |
| Learning rate / WD | 5e-5 / 0.01 |
| Warmup | 300 |
| lambda_feedback | 1.0 |
| lambda_observed | 1.0 |
| lambda_why | 1.0 |
| lambda_plan | 1.0 |
| DataLoader workers | 2 |
| keep-local | 0，实际 save 事件 local=null |

### 8.4 B 组实际日志和 checkpoint

日志文件：

work_20261117/astra_agent_sft_v2_cog_16gpu/logs/train_formal0.jsonl

日志统计：

- 501 条 step 事件。
- 4 条 save 事件。
- 1 条 start 事件。
- 1 条 done 事件。
- start 事件：world=16、micro_bs=1、accum=1、global_batch=16、samples=32,681。
- trainable=66,060,288、total=4,503,876,096。
- loss formula 记录为 action + feedback + observed + why + plan。
- 完成 step=10,000。
- 完成耗时 elapsed_s=53,941.5，约 15.0 小时。
- checkpoint 保存点：2,500 / 5,000 / 7,500 / 10,000。
- final adapter 文件大小 264,320,456 bytes。
- final OBS checkpoint：

obs://<BUCKET>/astra_agent_sft_v2_cog_16gpu/checkpoint-10000

四次 save 均记录 obs_ok=true、obs_files=8。

### 8.5 Cog launcher 与正式日志的差异

当前目录中的 scripts/launch_cog_pool_16_formal.sh 与已完成训练日志有几项差异：

| 项目 | 当前 launcher 文件 | 已完成训练日志 |
|---|---|---|
| Save interval | save_steps=1000 | 实际保存于 2500 / 5000 / 7500 / 10000 |
| keep-local | keep_local=1 | save 事件 local=null |
| OBS URI | 带 /formal10k_20261117_01 子路径 | obs://.../astra_agent_sft_v2_cog_16gpu/checkpoint-* |
| 输出目录 | formal10k_20261117_01 子目录 | 日志记录在父 run 目录的 train_formal0.jsonl |

因此，当前 launcher 可以作为 2×8 卡、world16、训练入口和环境检查的参考，但不能当作已完成正式训练的逐字原始启动命令。上面列出的 save interval、OBS 路径和 local 保存方式以实际日志为准；其余未直接写入日志的参数以训练入口默认值和 launcher 共同佐证。

## 9. 关键代码审计：A 组 Action SFT 存在重复分片

这是此次核对最重要的发现。

### 9.1 问题出现在哪里

Action trainer 在创建 Dataset 时，把当前分布式 rank 和 world 传给了 Dataset：

~~~python
ds = AgentSFTv2Dataset(
    ...,
    limit=a.limit or None,
    rank=rank,
    world=world,
)
~~~

而 src/agent_sft_v2_dataset.py 内部会执行：

~~~python
if world > 1:
    items = items[rank::world]
~~~

所以数据已经按 8 卡在 Dataset 内切分一次。

随后 src/agent_sft_v2_train.py 又创建 DistributedSampler：

~~~python
sampler = DistributedSampler(
    ds,
    num_replicas=world,
    rank=rank,
    shuffle=True,
    seed=0,
    drop_last=True,
)
~~~

这导致同一数据流先按 rank 切分一次，再通过 DistributedSampler 对每个 rank 的本地 Dataset 再切分一次。

### 9.2 对 A 组实际数据覆盖率的影响

已确认的基础数据量为 32,681 条 train/tier1 decision turns。

按照当前代码推导：

- Dataset 第一次按 8 卡切分后，每卡约 4,085–4,086 条。
- Action 日志 rank 0 的 samples=4,086，正好对应第一次切分后的本地 Dataset 长度。
- DistributedSampler 又对每个 rank 的本地 Dataset 按 8 卡参数切分，每卡每个 sampler epoch 约 510 条。
- 8 卡合计每个 sampler epoch 大约遍历 4,080 条不同样本。
- 这只占完整 32,681 条样本的约 12.5%。

因此 A 组虽然每步 global batch=16，但不是每轮遍历全部 32,681 条数据，而是在双重切分后的子集上反复训练。

A 组日志的 samples_seen=20,000 是 rank 本地累计值，因为 Action trainer 只累加本地 attn.shape[0]，没有乘以 world size。日志中的 epoch_equiv=4.895 用本地 Dataset 长度 4,086 计算，也没有反映第二次 sampler 分片。

按 10,000 steps × global batch 16 估算，全局总样本曝光量约 160,000；相对于约 4,080 条被覆盖的唯一样本，平均重复曝光约 39 次。该重复曝光数量是根据代码和训练步数推导的估算，不是日志直接记录的指标。

### 9.3 B 组为什么没有同样问题

Cog trainer 创建 Dataset 时显式使用 rank=0、world=1，因此 Dataset 保留完整的 32,681 条 train/tier1 样本；随后只通过 DistributedSampler 按 world=16 分片一次。

这与 Cog 日志中的 samples=32,681 一致。因此 B 组当前的数据分片实现是正确的单次分片方式。

### 9.4 Action SFT 后续正确修复方式

Dataset 不应该预先按 rank 切分；将分布式切分统一交给 DistributedSampler：

~~~python
ds = AgentSFTv2Dataset(
    a.data,
    vi,
    proc,
    split_role=a.split_role,
    tiers=tuple(x for x in a.tiers.split(",") if x),
    n_recent=a.n_recent,
    max_images=a.max_images,
    min_pixels=a.min_pixels,
    max_pixels=a.max_pixels,
    limit=a.limit or None,
    rank=0,
    world=1,
)

sampler = DistributedSampler(
    ds,
    num_replicas=world,
    rank=rank,
    shuffle=True,
    seed=0,
    drop_last=True,
)
~~~

这样每张卡都从完整 Dataset 出发，由 DistributedSampler 只切分一次。8 卡合计每个 sampler epoch 可覆盖约 32,680 条样本，而不是约 4,080 条。

同时应将 Action trainer 的全局 samples_seen 统计改为本地 batch size × world，避免把 rank-local 样本曝光量误认为全局量。

修复后先执行短 smoke，验证：

1. 每个 rank 的 Dataset 初始长度都为 32,681。
2. 每卡 sampler 的长度约为 32,680 / 8。
3. 所有 rank 的 sampler index 集合互不重叠。
4. 所有 rank 合并后的 index 覆盖完整训练集（drop_last 时允许舍弃极少数尾部样本）。
5. 日志 global batch、samples_seen、epoch-equivalent 统计口径一致。

**本次仅核对并记录问题，没有修改远端训练脚本或 checkpoint。**

## 10. 复现配置注意事项

### 10.1 本次 10K 实验应使用的配置来源

- Action：configs/agent_sft_v2_10k.yaml、scripts/run_10k_pb3.sh 和实际 train.jsonl。
- Cognitive：src/agent_sft_v2_cog_train.py、scripts/launch_cog_pool_16_formal.sh（需要注意第 8.5 节参数差异）和实际 train_formal0.jsonl。
- 数据统计：data/agent_sft_v2_A/manifest.json。
- 认知标签统计：data/agent_sft_v2_A_cog/manifest_cog.json。

### 10.2 不要混用旧的 900-step 配置

以下文件属于此前旧实验路径，不是本次两组 10K 训练的配置：

- configs/action_sft.yaml
- configs/cognitive_distill.yaml
- 旧入口 src/train.py

旧配置使用约 900 steps、micro batch 4、gradient accumulation 4、max_len 1024、336 图像等参数；不能将它们写成本次 10K 的训练配置。

### 10.3 复现前检查清单

~~~bash
# 数据文件
test -f data/agent_sft_v2_A/manifest.json
test -f data/agent_sft_v2_A/episodes.jsonl
test -f data/agent_sft_v2_A/turns.jsonl
test -f data/agent_sft_v2_A/view_tar_index.sqlite
test -f data/agent_sft_v2_cog/cognition.jsonl

# 模型文件，先复用已有文件，避免重复下载
test -d models/Qwen3-VL-4B-Instruct

# NPU / Python 环境
python -c "import torch,torch_npu,transformers,peft; print(torch.__version__,torch_npu.__version__,transformers.__version__,peft.__version__); print(torch.npu.device_count())"

# 数据量口径
# 全局 train/tier1 turns 应为 32681
# Cog trainer start event samples 应为 32681
# 修复后的 Action trainer：每个 rank 创建完整 Dataset，再由 sampler 分片
~~~

## 11. Checkpoint 与结果解释边界

### 11.1 已完成的 OBS checkpoint

A 组：

obs://<BUCKET>/astra_agent_sft_v2_qwen3vl4b_10k/checkpoint-10000

B 组：

obs://<BUCKET>/astra_agent_sft_v2_cog_16gpu/checkpoint-10000

两组 final save 均记录 adapter 文件大小 264,320,456 bytes、obs_ok=true、obs_files=8。保存逻辑包含 adapter 权重、adapter config、optimizer、scheduler、trainer state、training config 和随机状态等恢复所需文件。

### 11.2 训练结果应该如何解读

1. 10,000 optimizer steps 和 OBS 上传成功，证明训练优化过程完成，不等于 RoboDojo 成功率已经提高。
2. 本次核对的是数据、训练脚本、训练超参数、训练日志和 checkpoint；没有把训练 loss 当作任务成功率，也没有编造评测结果。
3. 两组 global batch 都是 16，但 A 组存在重复分片，B 组只分片一次，因此目前不能将两组当作完全公平的数据覆盖率对照。
4. Cog 新增的认知监督来自结构化 trace / receipt 的确定性构造，不应表述为 Astra 隐藏 CoT 蒸馏。
5. 如果要做严格的 Action vs Cognitive 对照，应先修复 A 组采样，再用相同全量 Dataset、相同 split、相同图像处理、相同 global batch 和 optimizer steps 重跑 Action baseline；评测时统一 RoboDojo split、seed、episode 数和 checkpoint 选择规则。

## 12. 本次核对的证据文件

远端工程文件：

- configs/agent_sft_v2_10k.yaml
- scripts/start_10k.sh
- scripts/run_10k_pb3.sh
- scripts/launch_cog_pool_16_formal.sh
- src/build_agent_sft_v2.py
- src/agent_sft_v2_dataset.py
- src/agent_sft_v2_train.py
- src/build_agent_sft_v2_cog.py
- src/agent_sft_v2_cog_dataset.py
- src/agent_sft_v2_cog_train.py
- data/agent_sft_v2_A/manifest.json
- data/agent_sft_v2_A_cog/manifest_cog.json

实际训练日志：

- work_20261117/astra_agent_sft_v2_qwen3vl4b_10k/logs/train.jsonl
- work_20261117/astra_agent_sft_v2_cog_16gpu/logs/train_formal0.jsonl
