# RoboDojo → AgentVLA：五类能力的蒸馏数据划分与样本规范

> 目标：从 `Agent-as-Policy/agent-as-policy-robodojo` 中提取可用于 VLA 监督微调（SFT）的五类数据：任务理解、任务规划、阶段与当前状态推理、失败触发与恢复、动作精准控制。
>
> 训练设定：**做离线行为蒸馏 / 多任务 SFT。**

数据集：<https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo>
官方说明：<https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo/blob/main/docs/DETAILS.md>

---

## 0. 总体判断与数据集边界

RoboDojo seed 0 发布版包含 2,100 条正式评分 Episode、16 条 unstable Episode、81,279 个有序 Trace 事件、69,986 次工具调用、108,987 张 Agent 实际接收的图片，以及每个 Episode 的三路相机录像。每条 Episode 的 Parquet 行包含任务指令、完整 Prompt、Agent 对外消息、Trace、结果、视频地址和 Trace 文件地址。官方说明该发布版记录的是 gpt-6-astra 在 Codex 中以 high effort 运行的完整 seed 0 评测过程。

重要限制：

1. 数据集**不提供 Agent 内部完整 reasoning/CoT 文本**。`tokens.reasoning` 是 Token 数量统计，不是思维链内容。可蒸馏的是可观察行为：Agent 对外消息、工具选择、工具参数、动作执行反馈、阶段更新和恢复行为。
2. 这是 seed 0 的正式评测记录，不是大规模专家遥操作训练集。若把它用于训练，seed 0 就不能再作为未见测试集报告。应按 `episode_id` / layout 分组切分，并另找新 seed、新布局或独立任务作最终测试。
3. 动作主体是 `run` 里的高层 Cartesian / 关节命令及其执行结果，不等于高频率、连续、逐控制周期的 joint/velocity/torque 轨迹。貌似只可以蒸馏任务级规划、技能序列、末端位姿目标和夹爪动作；不能直接声称它包含完整高频控制轨迹。
4. Parquet 中 `traces[].output` 会被截断到 2,000 字符。构建动作和恢复样本时，应通过 `trace_url` 读取对应完整 `traces/<episode_id>.jsonl.gz`，不能只依赖截断后的字段。

### 0.1 原始目录与核心字段

| 原始位置 / 字段 | 内容 | 本方案用途 |
|---|---|---|
| `episodes/*.parquet` | Episode 主表；任务、结果、消息、Trace 索引、视频地址 | 所有数据集的索引入口 |
| `traces/<episode_id>.jsonl.gz` | 完整按时间排序的事件流 | 规划、状态推理、失败恢复、动作还原 |
| `traces[].kind=launch` | 任务启动信息和初始观测 | 任务理解、初始状态 |
| `traces[].kind=message` / `text` | Agent 对外消息 | 任务理解、规划、状态更新、恢复说明 |
| `traces[].kind=tool_call` | `tool`、`arguments_json`、`output`、`ok`、`image_keys` | 决策、测量、动作和结果反馈 |
| `traces[].kind=error` | Harness / stream error 事件 | 区分工具/运行异常；不是全部物理失败 |
| `instruction` | 正式任务指令 | 任务理解和规划输入 |
| `prompt_text` | Agent 收到的完整任务与工具规则 Prompt | 任务约束、操作规则上下文 |
| `views/` | Agent 实际接收的 PNG 图片及 sidecar JSON | 多视角视觉输入、图像—Trace 对齐 |
| `videos/<episode_id>/` | `head.mp4`、`left_wrist.mp4`、`right_wrist.mp4` | 动作过程、执行前后状态验证 |
| `tasks/tasks-s0.parquet` | 官方任务配置及维度统计 | 任务分层和分析 |

---

## 1. 五类数据集的总体划分

建立五个**逻辑数据子集**，每个子集有清楚的训练目标、输入和监督目标。它们不是五套互不相关的原始数据；同一 Episode 可以分别贡献任务理解、规划、状态推理、恢复和动作样本。

| 子集 | 能力目标 | 主要监督目标 | 核心来源 |
|---|---|---|---|
| `D1_task_understanding` | 任务理解 | 从指令和初始场景提取目标、对象、关系、约束和成功条件 | `instruction`、`prompt_text`、launch 图像、早期 Agent message |
| `D2_task_planning` | 任务规划 | 产生有序子目标、依赖关系、技能序列和整体计划 | instruction、launch、Agent message、完整 tool-call 序列 |
| `D3_state_phase_reasoning` | 阶段与当前状态推理 | 判断当前阶段、已完成/未完成事项、当前物理状态和下一步决策 | 时间窗口内的图像、历史动作、工具反馈、Robot State、message |
| `D4_failure_recovery` | 失败触发与恢复 | 发现异常、描述证据、分析原因、选择恢复动作并验证结果 | 异常前后 Trace、`ok`、完整 tool output、图像/视频、后续 message 和 action |
| `D5_action_precision` | 动作精准能力 | 把视觉/状态/目标转成机械臂、位姿、夹爪和技能动作 | `run`/`step` 参数、measure 结果、Robot State、动作执行反馈和视频 |

**推荐工程形态：**先将五类样本分别导出为 JSONL，便于质量检查、统计和消融；训练时再按 `task_type` 混合成一个多任务 SFT 数据流。不是必须训练五个独立模型。

---

## 2. D1：任务理解（Task Understanding）

### 2.1 要让 VLA 学会什么

从自然语言指令和初始图像中，理解：

- 任务最终要达到什么状态；
- 涉及哪些对象、容器、工具和目标区域；
- 对象之间需要满足什么关系；
- 指令中有哪些顺序、颜色、类别、位置或安全约束；
- 什么状态可以视为任务完成。

任务理解的输出应是**结构化任务目标**，而不是直接生成机械臂动作。它回答“要完成什么”，不回答“具体怎么一步步做”。

### 2.2 原始数据来源

| 来源 | 用法 |
|---|---|
| `instruction` | 主要任务语义，必须保留 |
| `prompt_text` | 补充任务规则、动作预算和工具约束；不要无差别地把整份巨大工具说明塞进每个样本 |
| `launch` 的初始三路图片及 `image_keys` | 确定指令中的对象是否在画面中、初始布局如何 |
| Episode 的 `task`、`base_task`、`variant`、`category` | 元数据和任务分层，不直接当作自然语言答案 |
| 早期 `message` | 可作为 Teacher 对任务目标的表达，但需检查它是否只是重复指令 |

### 2.3 监督格式

```json
{
  "task_type": "task_understanding",
  "episode_id": "<episode_id>",
  "input": {
    "instruction": "<原始 instruction>",
    "images": {
      "head": "<launch image key>",
      "left_wrist": "<launch image key>",
      "right_wrist": "<launch image key>"
    },
    "relevant_constraints": "<从 prompt 提取的任务相关约束>"
  },
  "target": {
    "goal": "<一句话描述最终目标>",
    "objects": ["<对象及可见属性>"],
    "relations": ["<对象之间的目标关系>"],
    "constraints": ["<顺序、区域、类别等约束>"],
    "success_condition": "<可观察的完成条件>"
  }
}
```

`objects`、`relations` 等字段是加工后的标签；原始数据并没有直接提供统一的对象关系标注。优先从指令和视觉中能可靠确定的内容构建，无法确定的字段留空或标记 unknown，不要臆造。

### 2.4 数据集中的真实例子

**Episode：`s0_l000_classify_objects_by_language`**

原始 `instruction`：

```text
Put car objects into the left basket, watch objects into the middle basket,
and wooden_toy objects into the right basket.
```

Parquet 中可见的 Agent 开始消息（展示片段）：

```text
I’ll sort both cars into the left basket, both watches into the middle basket,
and both wooden ...
```

该 Episode 的主表记录为 `outcome=success`、`score=1.0`，工具调用统计为 44 次（其中 `measure=10`、`run=34`）。

可以加工成的任务理解目标：

```json
{
  "goal": "按类别将桌面物体放入对应篮子",
  "objects": ["car", "watch", "wooden_toy"],
  "relations": [
    "car -> left basket",
    "watch -> middle basket",
    "wooden_toy -> right basket"
  ],
  "success_condition": "每个物体均进入其类别对应的篮子"
}
```

最后这段 JSON 是建议构建的监督标签，不是 Parquet 原始字段。

### 2.5 样本筛选建议

- 优先选择指令明确、初始图片可辨认、最终结果可验证的 Episode。
- 保留需要从语言理解类别映射、相对位置和顺序约束的任务。
- 视觉中无法辨认的对象属性，不应只因 Agent 后来成功就自动作为初始视觉真值；必要时用测量、后续图像或任务元数据核验。

---

## 3. D2：任务规划（Task Planning）

### 3.1  VLA 学习

从“理解目标”推进到“安排实现目标的步骤”。重点是：

- 将长任务拆成有意义的子目标；
- 确定子目标之间的先后和依赖关系；
- 选择需要的技能组合（观察、测量、抓取、搬运、放置、验证等）；
- 规划左右臂的使用和必要的复位；
- 在计划依赖未知执行结果时保留检查点，而不是盲目把所有动作串起来。

规划监督不等于复制 Agent 的每句解释。最重要的标签是**从任务目标到有序子目标/技能序列的映射**。

### 3.2 原始数据来源

| 来源 | 用法 |
|---|---|
| `instruction` + launch images | 规划的输入条件 |
| `traces[].kind=message` | Teacher 对外表达的计划、子目标和下一阶段意图 |
| `traces[].kind=tool_call` | 实际执行顺序，校验计划是否落实 |
| `run` 中有序 `steps` | 技能序列与动作顺序的强监督 |
| `measure` 调用 | 规划中何时需要测量/获取空间信息 |
| `outcome`、`score` | 作为 Episode 结果元信息，不足以单独证明每个中间计划步骤正确 |

### 3.3 建议的监督格式

```json
{
  "task_type": "task_planning",
  "episode_id": "<episode_id>",
  "input": {
    "instruction": "<原始 instruction>",
    "initial_images": ["<image keys>"]
  },
  "target": {
    "plan_summary": "<短的计划概要>",
    "subgoals": [
      {"id": "g1", "goal": "<子目标1>"},
      {"id": "g2", "goal": "<子目标2>"}
    ],
    "dependencies": [["g1", "g2"]],
    "skill_sequence": ["observe", "measure", "grasp", "transfer", "place", "verify"],
    "replan_conditions": ["<哪些结果出现时需要重新观察或改计划>"]
  }
}
```

其中 `dependencies`、`replan_conditions` 通常需要从工具调用顺序、Prompt 规则和执行反馈中加工，不能声称是数据集直接提供的标签。

### 3.4 数据集中的真实例子

**Episode：`s0_l000_cover_blocks`**

原始 `instruction`：

```text
Cover the blocks from left to right, remember their colors,
then uncover them in the order: red, green, then blue.
```

Parquet 中可见的 Agent 规划消息（原表展示片段）：

```text
I’ll cover left red, middle blue, then right green,
and uncover red, green, then blue before ret...
```

主表记录：`outcome=success`、`score=1.0`、`tools.calls=28`、`measure=10`、`run=18`。

可加工出的规划标签：

```json
{
  "plan_summary": "先从左到右覆盖三个积木并记住颜色，再按红、绿、蓝顺序揭开",
  "subgoals": [
    {"id": "g1", "goal": "识别左、中、右三个位置的积木颜色"},
    {"id": "g2", "goal": "覆盖左侧积木"},
    {"id": "g3", "goal": "覆盖中间积木"},
    {"id": "g4", "goal": "覆盖右侧积木"},
    {"id": "g5", "goal": "按红、绿、蓝顺序揭开积木"},
    {"id": "g6", "goal": "检查结果并复位机械臂"}
  ],
  "dependencies": [["g1", "g2"], ["g2", "g3"], ["g3", "g4"], ["g4", "g5"]]
}
```

这是基于任务要求和 Agent 消息整理的监督样例；更精确的逐步技能序列要从该 Episode 的完整 Trace 里关联 `tool_call` 后再生成。

### 3.5 训练注意事项

- 规划样本优先使用最终成功、且执行序列与目标一致的 Episode。
- 不要把失败 Episode 的原计划一概标成正确计划；可以保留其“原计划”，但必须带上后续失败反馈，供阶段推理或恢复任务使用。
- 计划应描述可执行的子目标，不要把 Agent 的工具 API 名称当作唯一计划表示。对 VLA 更有迁移价值的是 `grasp object A`、`place object A at region B` 这类语义技能。

---

## 4. D3：阶段与当前状态推理（Phase & State Reasoning）

### 4.1 要让 VLA 学会什么

这个子集回答：**任务执行到哪里了？当前物理状态是什么？下一步该做什么？**

要学习的内容包括：

- 当前任务阶段（例如 locate / grasp / lift / transfer / place / verify）；
- 哪些子目标已完成、哪些未完成；
- 当前对象在哪里、是否被夹住、是否已经放置；
- 最近一次动作的结果是否符合预期；
- 下一步应继续、重新观察、重新测量还是修改计划。

这里的 `phase` 标签通常需要由我们根据任务计划、动作意图和执行状态**事后重建**。RoboDojo 没有为每个 Trace 事件直接提供统一阶段标签。

### 4.2 原始数据来源

- 当前时刻图像：`traces[].image_keys` 对应 `views/`。
- 历史动作：前面若干条 `tool_call` 的 `tool` 与 `arguments_json`。
- 历史结果：工具 `output`、`ok`，以及完整 JSONL Trace 中的输出。
- Agent 的状态更新：相邻 `message`。
- Robot State：launch / observe / run / step 返回内容中的 TCP、关节、夹爪等状态（按实际存在字段读取）。
- 任务目标和已生成的子目标：`instruction` 以及 D2 规划结果。

### 4.3 监督格式

```json
{
  "task_type": "state_phase_reasoning",
  "episode_id": "<episode_id>",
  "time_step": 18,
  "input": {
    "instruction": "<原始任务>",
    "current_images": ["<当前时刻 image keys>"],
    "robot_state": "<当前可用的机器人状态>",
    "history": [
      {"action": "<之前动作>", "feedback": "<之前结果>"}
    ],
    "plan": "<D2 计划>"
  },
  "target": {
    "current_phase": "<自由文本阶段描述>",
    "completed_subgoals": ["<已完成目标>"],
    "remaining_subgoals": ["<未完成目标>"],
    "current_world_state": "<当前物理状态描述及证据>",
    "next_decision": "<下一步决策>",
    "next_action": "<下一步技能或动作目标>"
  }
}
```

`current_phase` 可以采用统一命名便于统计，但建议保留可读的阶段描述，不必把模型限制在固定阶段类别里。重要的是输入历史与当前图片必须对齐到同一个时间点。

### 4.4 数据集中的真实例子

**Episode：`s0_l000_arrange_largest_number`**

原始 `instruction`：

```text
Arrange the numbers from left to right to form the largest possible number,
and place them on the pad.
```

Parquet 中可见的 Agent 消息序列片段：

```text
I’ll place the digits as 8720, upright and centered on the four pads,
then return both arms home.

The 8 is centered on the first pad.

I recovered the 2 after it slipped and now have a secure grasp.

The first three pads now read 872. I’ll move the 0 across the clear table area...
```

这是一个真实的成功 Episode：`outcome=success`、`score=1.0`、`tools.calls=36`、`measure=13`、`run=23`、`errors=1`。

可以按时间窗口构造如下样本：

```json
{
  "current_phase": "前三个数字已放置，正在处理最后一个数字",
  "completed_subgoals": ["确定数字顺序", "放置 8", "放置 7", "放置 2"],
  "remaining_subgoals": ["放置 0", "检查四个数字的顺序", "机械臂复位"],
  "current_world_state": "前 3 个 Pad 组成 872；Agent 报告数字 2 已重新稳定抓取",
  "next_decision": "将数字 0 移动到最后一个 Pad，并继续检查摆放状态"
}
```

上面是根据公开消息片段构造的示例标签。实际训练时，应以对应时间点的 `image_keys`、完整 tool output 和 Robot State 校验，不要仅凭消息文字推断物理状态。

---

## 5. D4：失败触发与恢复（Failure Trigger & Recovery）

### 5.1 失败类型

采用：

- 固定**样本结构**，不固定**失败原因词表**；
- `failure_detected` 可用 yes / no / uncertain 表示是否检测到异常；
- `evidence`、`diagnosis` 使用开放式文本；
- `recovery_action` 使用统一机器人动作格式；
- `recovery_result` 依据后续观测与执行结果记录。

可以保留 `failure_tags` 作为可选的、多标签分析字段，便于统计错误分布；它不是模型必须输出的核心目标，也不应限制诊断文本。换句话说，训练的是“发现与解释当前发生了什么，并选择合适恢复行为”，而不是背诵固定错误分类表。

### 5.2 原始数据来源

| 来源 | 作用 | 注意 |
|---|---|---|
| `traces[].ok` | 工具调用是否成功完成 | `false` 是工具报告失败；`null` 是 Episode 结束时仍在运行，不等于失败 |
| `traces[].output` | 执行结果、停止原因、动作结果 | Parquet 输出可能截断，应读取完整 JSONL |
| `traces[].kind=error` | Harness / stream 错误 | 不要把它等同于物理抓取失败 |
| `run` 返回的 `stopped`、`steps`、`obs` 等 | 具体哪一步停止、执行到哪里、停止理由和新观测 | 需根据实际返回结构解析 |
| 前后 `image_keys` / 视频 | 视觉状态变化、滑落、未抓住、位置偏差等 | `ok=true` 也可能出现物理失败 |
| 相邻 Agent `message` | Agent 是否发现异常、如何说明和恢复 | 这是可观察行为，不是内部 CoT |
| `outcome`、`score`、`official.ended_by` | Episode 最终结果 | 只能作为全局结果，不可把整条失败 Episode 的每个动作都标坏 |

### 5.3 建议的监督格式（开放式诊断）

```json
{
  "task_type": "failure_recovery",
  "episode_id": "<episode_id>",
  "input": {
    "instruction": "<原始任务>",
    "before_images": ["<异常前图像 keys>"],
    "previous_action": "<原动作>",
    "execution_feedback": "<工具返回和执行状态>",
    "after_images": ["<异常后图像 keys>"],
    "history": "<相关历史状态和计划>"
  },
  "target": {
    "failure_detected": "yes | no | uncertain",
    "evidence": "<指出图像/状态/执行反馈中观察到的具体证据>",
    "diagnosis": "<自由文本解释当前可能出了什么问题；不使用封闭原因选项>",
    "recovery_decision": "<重新观察、重新测量、重试、改路径、调整目标或重新规划等自然语言决策>",
    "recovery_action": "<可执行的标准化机器人动作>",
    "recovery_result": "success | failure | uncertain"
  }
}
```

这里的 `yes/no/uncertain` 只表达“有没有识别到异常”，不是失败原因分类。`diagnosis` 是开放文本。

### 5.4 数据集中的真实例子：成功恢复

**Episode：`s0_l000_arrange_largest_number`**

Parquet 的 Agent 消息中有明确记录：

```text
I recovered the 2 after it slipped and now have a secure grasp.
```

同一个 Episode 最终 `outcome=success`、`score=1.0`，并且 `tools.errors=1`。

可加工成：

```json
{
  "failure_detected": "yes",
  "evidence": "数字 2 在此前搬运/抓取过程中发生滑落；后续 Agent 消息报告已重新抓取并获得稳定夹持",
  "diagnosis": "原抓取状态没有保持住，物体滑落，需要重新获得可靠抓取",
  "recovery_decision": "恢复对数字 2 的抓取，然后再继续未完成的摆放计划",
  "recovery_result": "success"
}
```

注意：Parquet 中公开的消息片段足以确认 Agent 声称发生滑落并恢复，但要构建真正的 `before_images`、`after_images`、精确恢复动作和时序标签，必须从该 Episode 的完整 Trace 与视频中定位对应的 tool call，不能用上面加工示例代替原始动作记录。

### 5.5 数据集中的真实例子：Episode 最终失败

**Episode：`s0_l000_build_tower`**

主表记录：

```json
{
  "episode_id": "s0_l000_build_tower",
  "instruction": "Build a tower using the wooden blocks and wooden boards.",
  "outcome": "fail",
  "score": 0.3,
  "tools": {
    "calls": 54,
    "measure": 22,
    "run": 31,
    "assess": 1,
    "errors": 7
  },
  "official": {
    "take_action_cnt": 943,
    "action_budget": 1050,
    "ended_by": "agent_end"
  }
}
```

这条样本可用于筛选“需要分析的失败 Episode”，但**不能直接把 54 次调用、31 次 run 全部标记成错误动作**。要从完整 Trace 找到具体异常前后片段，才可生成动作级纠错样本。如果无法确定哪个动作导致失败，样本可以只用于最终状态判断，不用于提供确定的恢复动作标签。

### 5.6 失败数据的筛选规则

- `ok=false`：是工具失败信号，进入候选池；需读取输出确认失败含义。
- `ok=true`：不代表物理动作一定成功；仍需比较动作前后图片、Robot State、目标是否到达。
- `ok=null`：表示调用未完成/状态未知，标为 uncertain，不能当成确定失败。
- Episode `outcome=fail`：只代表任务最终失败；不代表该 Episode 所有中间动作都是负样本。
- 只有能从后续记录确认恢复动作和恢复结果时，才将该动作作为正向恢复监督。
- 没有可验证恢复动作的失败片段，可以训练异常识别或状态判断，但不要编造“正确恢复动作”。

---

## 6. D5：动作精准能力（Action Precision）

### 6.1 要让 VLA 学会什么

从视觉、Robot State、目标和历史状态，产生精确且可执行的机器人动作：

- 选择左臂、右臂或双臂；
- 选择末端位姿移动、相对位移、关节动作、夹爪控制或复位；
- 预测目标位置和姿态；
- 选择抓取、转移、接触、放置、撤离等动作意图；
- 使用测量结果作为目标位置依据；
- 根据动作反馈判断是否到达目标。

### 6.2 原始数据来源

| 来源 | 内容 |
|---|---|
| `run` 工具的 `arguments_json.steps` | 一次调用中有序的动作程序，最主要的动作来源 |
| `step` 工具调用参数 | 单次或双臂事务式动作；正式 Episode 中数量相对少，不能假设它是主要来源 |
| `measure` 输入与输出 | 图像像素、相机、机械臂坐标系下 XYZ、可选物体平面姿态/尺寸 |
| `observation_id` / 当前观测 | 确定动作对应哪一帧观测 |
| Robot State | TCP、关节、夹爪状态等实际存在的状态字段 |
| `run` / `step` 输出 | 是否到达、位置误差、停止原因和新的观测 |
| `views/`、三路视频 | 动作发生前后视觉状态与实际物体变化 |

官方接口中，`step` 的命令包括 `move_ee`、`move_delta`、`move_joints`、`home`、`gripper`、`hold`；动作还包含 `intent`、`measurement_id`、`evidence` 等字段。`run` 支持最多 20 个按序执行的步骤，并可在步骤中调用测量、引用测量标签、指定左右臂、末端移动、夹爪和动作意图。

### 6.3 动作转换原则

**不把原始 DSL 字符串直接当成最终 VLA Action。** 解析成标准化的动作结构，并保留原始命令方便审计。

至少输出两种动作表示：

1. `semantic_action`：技能意图和动作语义，例如 `grasp(target=red_block)`、`place(target=pad_1)`。
2. `robot_action`：可供目标机器人执行/学习的数值动作，例如末端位置、旋转、夹爪值或关节目标。

动作坐标必须能追溯到原始机械臂坐标系和测量记录。跨机器人迁移时，再通过目标机器人的坐标变换和动作适配器映射。

### 6.4 监督格式

```json
{
  "task_type": "action_precision",
  "episode_id": "<episode_id>",
  "time_step": 24,
  "input": {
    "instruction": "<原始任务>",
    "images": ["<当前图像 keys>"],
    "robot_state": "<当前 TCP / joints / gripper 等>",
    "target_object_or_region": "<动作目标>",
    "measurement": {
      "camera": "<top / left_wrist / right_wrist>",
      "pixel_uv": ["<u>", "<v>"],
      "xyz": ["<x>", "<y>", "<z>"],
      "coordinate_frame": "<left/right arm base frame>",
      "measurement_status": "<实际 z_from / status>"
    }
  },
  "target": {
    "arm": "left | right | both",
    "semantic_action": "<grasp / transfer / place 等>",
    "command": "<ee / delta / joints / open / close / home / hold>",
    "target_position_m": ["<x>", "<y>", "<z>"],
    "target_rotation_quaternion": ["<w>", "<x>", "<y>", "<z>"],
    "relative_delta_m": ["<dx>", "<dy>", "<dz>"],
    "gripper_target": "<open / close / width>",
    "speed_profile": "<precision / transit>",
    "execution_feedback": "<reached / error / stop reason>"
  }
}
```

上面是推荐格式；某个动作不适用的字段应省略或设为 null，不能强行生成目标姿态或夹爪值。数值必须从真实参数/测量/状态中解析，不得从文字猜测。

### 6.5 数据集中的真实例子：动作指令长什么样

`documents/prompts/arrange_largest_number-346cd235.md` 中给出了官方 `run` 工具调用格式示例（**这是工具接口/Prompt 文档中的语法示例，不应冒充为某条 Episode 的原始 Trace**）：

```json
{
  "observation_id": "o7",
  "evidence": {
    "clearance": "path above objects clear",
    "target_unchanged": "objects unmoved"
  },
  "steps": [
    "? g: L top 180,214 z=.03 left object top",
    "L ee g+0,0,.10 down90 plan obs & R d 0,0,.05 retreat",
    "L ee g+0,0,.02 obs",
    "L ee g+0,0,-.01 contact slow",
    "L close gap>2",
    "L d 0,0,.015 grasp"
  ],
  "show": "lw"
}
```

这里展示了动作链的真实语法元素：先通过像素进行测量，给测量命名为 `g`；然后左臂移动到测量点上方，再接近目标、接触、闭合夹爪，最后抬升；右臂可同步执行撤离动作。

可加工的动作序列示意：

```json
[
  {"arm": "left", "action": "measure", "camera": "top", "pixel_uv": [180, 214]},
  {"arm": "left", "action": "move_ee_relative_to_measurement", "delta_m": [0, 0, 0.10], "orientation": "down90", "intent": "observe"},
  {"arm": "left", "action": "move_ee_relative_to_measurement", "delta_m": [0, 0, 0.02], "intent": "observe"},
  {"arm": "left", "action": "move_ee_relative", "delta_m": [0, 0, -0.01], "intent": "contact", "speed": "precision"},
  {"arm": "left", "action": "gripper_close", "intent": "grasp"},
  {"arm": "left", "action": "move_ee_relative", "delta_m": [0, 0, 0.015], "intent": "grasp"}
]
```

上述转换仅保留了 DSL 中可直接确认的动作语义。真正训练时，`g` 必须连接同一 Episode 前面的 `measure` 返回 XYZ；此外要用动作前 TCP 计算相对位移对应的绝对目标，并保留坐标系。不能把 `g` 当作固定数值，也不能丢弃观测 ID。

### 6.6 精准动作样本的质量门槛

- 必须能关联正确的前置观测、测量结果和机械臂状态。
- 对 `z_from=uncertain`、异常 fallback、像素落在机械臂轮廓上等测量，应标记低置信或排除出高精度正样本。
- 目标未到达、动作中止或夹爪状态不确定的样本，不应无条件当作成功动作标签。
- `reached=true` 或误差较小可作为动作执行质量信号，但最终物理目标是否完成仍需结合图像/任务状态。
- 该数据适合学习 Cartesian waypoint、技能动作和夹爪控制，不足以单独训练完整的高频 torque/velocity 控制策略。

---

## 7. 五个数据子集如何一起训练：多任务 SFT

### 7.1 推荐方式

**逻辑上拆成五个数据子集，训练时使用一个共享 VLA 做多任务 SFT。**

工程上可以先存成：

```text
agentvla_robodojo_distill/
  task_understanding.jsonl
  task_planning.jsonl
  state_phase_reasoning.jsonl
  failure_recovery.jsonl
  action_precision.jsonl
  split_manifest.json
```

每条样本都带 `task_type`，训练时可以采用统一输入模板：

```text
[TASK_TYPE=task_planning]
Instruction: ...
Images: ...
Robot state: ...
History: ...

Target: ...
```

模型共享视觉编码器和主体参数，依据 `task_type` 学习不同监督目标；也可以先用统一格式训练，再根据实际 VLA 架构决定是否设置轻量 Adapter / Head。初期不要为了五类能力就拆成五个互不相关的模型。

### 7.2 为什么还要分开保存？

分开保存是为了：

- 可以检查各能力样本是否正确；
- 可以控制不同能力在训练中的比例；
- 可以分别做消融实验；
- 可以排除质量较差的恢复/动作样本，而不影响其他能力数据；
- 方便以后增加其他 Agent 数据源。

### 7.3 建议的训练顺序

采用同一套多任务 SFT 框架，按数据质量逐步加入：

1. 先检查 D1、D2：确保任务目标和规划标签可靠。
2. 加入 D3：训练 VLA 根据历史和反馈维护当前阶段状态。
3. 加入 D5：把可解析的动作序列转成 VLA 的目标动作格式。
4. 加入 D4：只加入能够从图像/输出/后续动作验证的失败与恢复样本。
5. 进行联合训练，并分别评估五个能力，检查是否互相干扰。

这不是要求必须按五阶段训练五次；它是一种数据准备和逐步验收流程。模型可以在准备好五类数据后一次性做多任务 SFT。

### 7.4 多任务样本比例

RoboDojo 的五类样本数量不会自然平衡：一个长 Episode 可以产生很多动作窗口，但只产生一个任务理解样本；恢复样本又只来自有异常且可确认的局部片段。因此训练时不要简单按原始记录数量混合。

建议先统计每类可用样本数，再按任务目标设定采样比例；动作窗口和 Trace 窗口要设置每 Episode 上限，避免少数很长的 Episode 主导训练。第一轮以验证数据正确性为先，不预设固定百分比。

---

## 8. 训练集、验证集与测试集怎么切

**必须先按 Episode 分组切分，再从各组 Episode 生成五类数据。** 同一 Episode 的规划样本不能进 train、动作样本却进 test，否则会发生跨子集泄漏。

建议：

- 使用 `episode_id` 作为最小分组单位；
- 对同一任务的相近布局，尽可能按 `layout_id` / layout family 分组；
- Generalization 任务应单独检查 standard 与 `_random` 变体是否跨 split 泄漏；
- 把 seed 0 原始 Benchmark 结果作为历史参考，不再把已用于训练的 Episode 报成独立测试成绩；
- 最终泛化测试优先使用新 seed、新布局、未参与标签生成的任务组合，条件允许时再使用真实机器人数据。

由于 RoboDojo 只有 2,100 条正式 Episode，建议将它定位为**高价值 Agent 行为蒸馏数据**，与现有大规模 VLA 机器人数据共同使用，而不是取代基础动作预训练数据。

---

## 9. 首批任务与 Episode

| 能力 | 优先任务 / Episode | 原因 |
|---|---|---|
| 任务理解 | `classify_objects_by_language` / `s0_l000_classify_objects_by_language` | 类别—篮子映射明确，适合抽取目标和关系 |
| 任务规划 | `cover_blocks` / `s0_l000_cover_blocks` | 明确包含覆盖顺序、颜色记忆和反向揭开顺序 |
| 阶段与状态推理 | `arrange_largest_number` / `s0_l000_arrange_largest_number` | 消息中出现阶段进度、已放置数字和下一步任务 |
| 失败触发与恢复 | `arrange_largest_number` / `s0_l000_arrange_largest_number` | 可见数字 2 滑落后重新抓取并恢复的消息 |
| 失败分析 | `build_tower` / `s0_l000_build_tower` | 最终失败、score 0.3、7 次工具错误；需读完整 Trace 定位局部失败 |
| 动作精准 | `align_blocks`、`arrange_largest_number` 等有 `measure` + `run` 的 Episode | 可从测量—动作—结果中构造 Cartesian / waypoint 样本 |

这张表是首批候选，不表示每条 Episode 的每个步骤都可直接作为高质量正样本。

---

## 10. 数据处理时必须遵守的原则

1. **保留原始字段和加工字段的区别。** 所有生成的 plan、phase、diagnosis、success condition、对象关系等都标注为 derived label。
2. **不伪造 Teacher 内部思维链。** 只使用 Agent 对外消息和可观测行为；可以生成简洁的状态/计划摘要标签，但不能声称是 GPT-6 Astra 的内部 CoT。
3. **不把 Episode 成败当成逐动作标签。** Episode `fail` 不等于所有动作错误；Episode `success` 也不等于中间没有错误。
4. **失败诊断不固定原因词表。** 保留开放文本；必要时仅用少量通用字段组织输入输出。
5. **用完整 JSONL Trace，而非只用截断后的 Parquet output。** 尤其是 `run` 的分步骤结果和异常停止原因。
6. **用 `image_keys` 对齐视觉图像。** 必须核对 Episode、Trace step、item_id、图像 key 和时间顺序。
7. **测量结果必须可追溯。** `measure` 标签要链接到对应 XYZ、相机、像素、坐标系和可靠性信息。
8. **动作坐标与坐标系不能丢失。** 左/右臂 base frame、绝对/相对动作、旋转约定和单位要统一处理。
9. **不把 DSL 直接当成控制器轨迹。** 先解析成语义技能与数值动作，再映射至目标 VLA 的 action space。
10. **训练/测试按 Episode 分组。** 避免同一 episode 的不同任务视图落入不同 split。

---

## 11. 首版交付建议

首版数据处理不需要生成很复杂的标签体系，优先做以下结果：

| 产物 | 内容 | 首版验收条件 |
|---|---|---|
| `task_understanding.jsonl` | 指令 + 初始图片 → 结构化目标 | 目标、对象、约束可追溯到 instruction / image |
| `task_planning.jsonl` | 指令 + 初始图片 → 有序子目标与技能序列 | 计划顺序能被 Trace / 成功结果支持 |
| `state_phase_reasoning.jsonl` | 当前图片 + 历史 → 当前状态、阶段和下一决策 | 时间对齐正确，状态不只依赖 Agent 自述 |
| `failure_recovery.jsonl` | 异常前后观测 + 反馈 → 开放式诊断与恢复动作 | 恢复动作和结果可从后续 Trace/图像验证 |
| `action_precision.jsonl` | 图像 + Robot State + measurement → 标准化动作 | 坐标、单位、坐标系和动作反馈完整 |
| `split_manifest.json` | 每个 Episode 分配到 train/val/test | 一个 Episode 只能属于一个 split |

**推荐最终方案：五类数据独立质检、一个统一多任务 SFT 训练。** 先验证每类数据确实能从原始记录可靠地构建，再扩大规模和混合训练；不需要引入 RL。

---

## 12. 官方来源

- [RoboDojo Dataset Card：数据规模、Episode 表结构、真实行示例、Trace 和文件清单](https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo)
- [DETAILS.md：seed 0 发布选择、数据生成和完整性检查](https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo/blob/main/docs/DETAILS.md)
- [SCHEMA.md：数据 Schema](https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo/blob/main/docs/SCHEMA.md)
- [Tool Interface：工具 API、measure/step/run/assess 的参数定义](https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo/blob/main/documents/interfaces/interface-76b013ef.json)
- [arrange_largest_number Prompt：run DSL、动作语法和执行规则示例](https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo/blob/main/documents/prompts/arrange_largest_number-346cd235.md)
