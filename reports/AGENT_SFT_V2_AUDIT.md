# AGENT_SFT_V2_AUDIT — Astra Part A 多轮 Agent 蒸馏数据集重建报告

生成：2026-11-17（Asia/Shanghai）｜ 机器：华为云 notebook-pb-1｜ 作者：Astra-CogDistill-VLA 数据管线 v2
配套机器可读审计：`reports/AGENT_SFT_V2_AUDIT.json`｜ 数据目录：`data/agent_sft_v2_A/`

---

## 1. 实际 rollout 架构与 VLM 输出边界（第一道门禁的答案）

教师 = **gpt-6-astra，经 codex harness（backend=codex, effort=high）**，以 MCP 客户端身份连接
`astra_control` 工具服务器（RoboDojo 提交包 XPolicyLab/policy/AGP/agp_runtime，interface.json 已核对）。

真实数据流（全部由原始事件流与官方文档证实）：

```text
Task instruction (PROMPT.md, 中位 ~1.4M input tokens, 1.40M cached)
        ↓  codex 每轮全量重发上下文（含全部历史与图像）
VLM input: system prompt + 全部历史 assistant/tool 消息 + 当前图像
        ↓
VLM 原生输出 = 两种 item（无隐藏 CoT，官方 reasoning 加密未公开）:
   ① agent_message —— 教师对外公开的自然语言（A 组 4,500 条）
   ② mcp_tool_call —— 工具名 + JSON arguments（A 组 35,232 次调用）
        ↓  codex 路由（不做语义改写）
MCP server astra_control 实际执行: measure(3D 点测量) / run(≤20 步动作序列+字符串 DSL) /
step(单事务双臂) / observe / action_status / assess / goal
        ↓
Tool result = 文本 receipt（紧凑 JSON：ok/done/stopped/steps[]/points[]/labels/obs echo/budget）
            + 图像（result 内嵌，发布版以 <image KEY> 表示，KEY∈views/ WebDataset）
        ↓  完整回传进下一轮 VLM 输入（tool 消息）
任务终止 = assess（教师自评，仅记录）＋官方评测器独立判定
          (official_end 1,173 / agent_end 927；run_reward 由 RoboDojo 安装版判分)
```

**监督对象 = ①+②的逐字内容**（教师真正生成的东西）。低层机械臂子动作只存在于 `run.steps`
参数内部，是工具调用的载荷，绝不拆出来冒充独立 target。

## 2. CaPtain 方法与本项目数据结构的差异

| | CaPtain | 本项目（Agent-as-Policy RoboDojo seed0） |
|---|---|---|
| 教师输出 | Python 代码（code-as-policy） | 自然语言消息 + MCP tool call JSON（`run` 内含紧凑 DSL 字符串） |
| 执行层 | 机器人 API 直接跑代码 | astra_control 服务器执行，receipt JSON+图像回传 |
| 视觉 | 视频/帧输入 | launch 3 图 + 每 result 内嵌图像（views/，108,987 张） |
| 蒸馏目标 | 代码 | **tool call arguments + message text**（本管线的选择） |
| Receipt | 文本输出 | 结构化 JSON receipt（ok 三态/steps/points/obs echo/budget） |

结论：本项目无需也不能套 CaPtain 的代码监督；正确目标就是 MCP tool call 本身。

## 3. 旧处理流程的全部问题（逐条实测证实）

| # | 问题 | 证据（旧代码/数据实测） |
|---|---|---|
| 1 | 只训练 run/step 的 acts[0]，measure/assess/observe/action_status 全部不进目标 | 21,660 候选中 run 21,634+step 26；A 组另有 measure 10,665/assess 447/observe 33/action_status 1 |
| 2 | `a = acts[0]`（label_builder.py:91）丢子动作 | 55,803 子动作只留 21,325 行，34,478（61.8%）丢失；79.4% 的 run 调用 n_subactions>1 |
| 3 | receipt 不进输入：build_prompt 只序列化 command/args/intent | label_builder 写入 history_actions 的 ok/why 在 dataset.py __getitem__ 被丢弃；train.py 默认 manifest=steps_enriched.jsonl（非 _receipt 版） |
| 4 | 帧对齐：frame_index=steps_used（执行后回传计数），44% 缺失→第 0 帧 | dataset.py:189 `fidx = r.get("history_actions") and 0 or 0`；_frames 最近邻静默替代；videos/ 是评测器录像（每 official action 一帧），时间线与教师观察不同 |
| 5 | obs echo（tcp/joints/gripper）当决策前状态用 | 实为执行后回传；v2 保留但标注 provenance="tool_receipt_obs_echo"＋"是下一决策的输入" |
| 6 | reasoning 标签：因果连接词正则切分，`return ev, ev, it` 同句双填 | build_reasoning.py:66；observation_evidence≡diagnosis；4,385 条消息被制成"绝对认知标签" |
| 7 | `bool(s.get("ok"))` 缺失→False；correction=失败后首个动作；phase=intent 映射 | label_builder.py:123/107-116/23-34；全部弱标签冒充真值 |
| 8 | 旧 manifest 少 1 个 A episode | steps_all.jsonl 2,092 集；权威 split 2,098（A 1,049 含 s0_l043_solve_equation） |

## 4. 修改了哪些代码（全部新增，未覆盖旧版）

| 文件 | 作用 |
|---|---|
| `src/agent_trace_parser_v2.py` | 事件级解析：issued/completed 分离事件、arguments 字符串容错、receipt 双重 JSON 解包（unwrapped_layers 记录）、ok 三态、failure_evidence 不猜测 |
| `src/build_agent_sft_v2.py` | turn 重建（assistant 输出+对应 result 同轮）、视觉携带（carry-over+staleness gap 溯源）、Tier 1/3 分层、episodes/turns/reconciliation/excluded 四件套输出、manifest |
| `src/audit_agent_sft_v2.py` | §10 全部 A–F 审计 + 30 集抽样 preview + verdict |
| `src/inspect_preview.py` | 30 集逐条忠实性检查（10 项检查/集） |
| `src/render_check.py` | 用真实 Qwen3-VL-4B-Instruct processor 渲染多轮对话验证接口一致性 |
| `src/build_prompts_sidecar.py` | 教师完整 PROMPT.md sidecar（228 种去重，episodes 存 sha8 引用） |
| `scripts/dl_views_astra.sh` | views/ 40 tar（36.65 GiB）断点续传下载（已 40/40 完成） |

## 5. 修改前后的数据规模对比

| 指标 | 旧（steps_enriched/supervised） | 新（agent_sft_v2_A） |
|---|---:|---:|
| A 组 episode | 1,048（少 s0_l043_solve_equation） | **1,049**（权威 split 全覆盖） |
| 监督 turn/样本 | 21,660 | **34,633 tier1**（+599 tier3） |
| 覆盖工具 | run+step | **全部 6 个实际使用的工具** |
| 子动作保留 | 38.2%（21,325/55,803） | **100%**（verbatim arguments；15,867 个多步 run 完整保留） |
| receipt 进入输入 | 否（ok/why 被丢弃） | **是**（完整 result_texts + 结构化 receipt） |
| 视觉 | 评测器录像帧索引，44% 回退第 0 帧 | **52,814/52,814 教师真实图像 key 全部解析成功** |
| 教师消息 | 4,385 条被切分成伪标签 | **4,500 条逐字保留为 assistant text** |

## 6. Part A episode 对账

| 项 | 值 |
|---|---:|
| 官方发布 episode（2100 表） | 2,100 |
| split 创建者剔除（s0_l003_make_kong, s0_l008_classify_objects） | 2 |
| 权威 split 总数（robodojo_split.parquet） | 2,098 |
| **Part A（训练）** | **1,049**（success 570 / fail 479） |
| Part B（禁用） | 1,049（success 570） |
| A 中 trace 缺失 | 0（1,049/1,049 解析成功，0 失败） |
| A 中无有效交互 | 0 |
| A 中视频缺失 | 0（三视角 640×480 mp4 全在；但 v2 不再用它做训练视觉，见 §11） |
| 最终 A 组训练 episode | 1,049（train 997 / val 52，episode 级切分） |

DATA_SPLIT.md（1,048/1,044）与 TRAINING_METHOD.md（1,047/1,044）为旧口径，已由权威 parquet 修正。

## 7. 各工具调用的保留率（A 组，35,232 次）

| 工具 | 原始调用 | 完成有结果 | receipt ok=true | ok=false | unknown | 参数完整率 |
|---|---:|---:|---:|---:|---:|---:|
| run | 23,973 | 23,388 | 16,791 | 6,595 | 2 (+1 request_error) | 100% |
| measure | 10,665 | 10,664 | 10,338 | 326 | 0 (+1 request_error) | 100% |
| assess | 447 | 439 | 439 | 0 | 0 | 100% |
| step | 113 | 110 | 68 | 42 | 0 | 100% |
| observe | 33 | — | — | — | — | — |
| action_status | 1 | — | — | — | — | — |
| goal | 0（interface 存在但从未调用） | | | | | |

594 次调用在 episode 结束时仍在运行（ok=null，评测器即刻终止所致）——教师输出保留在
episodes.jsonl conversation 中，对应 turn 记 excluded（不静默丢弃）。

## 8. tool result / receipt 保留率

- result_texts：**100% 逐字保留**（旧版截 6,000 字符）；其中 113 次 run receipt 为双重 JSON 包装，
  解包层数记录在 `unwrapped_layers`。
- 结构化 receipt：100% 解析（ok 三态）；子步结果 38,189 ok + 3,979 failed 逐条保留；
  obs echo（tcp/joints/gripper/budget）100% 保留且带 `tool_receipt_obs_echo` 溯源。
- request accepted / execution completed / substep success / physical reach / task complete
  五个层级分开记录：`request_status`（completed/tool_error/no_result）、receipt.ok、
  substeps[].ok、substeps[].arms.*.outcome（reached/held_short…）、assess outcome。

## 9. 多子动作保留率

- 15,867 个 run 调用含 >1 个子步（占比 66.2%），全部 verbatim 保留在 arguments.steps
  （字符串 DSL 与结构化对象两种原生形态）。
- 旧管线丢失的 61.8% 子动作全部恢复；双臂协同（L&R 同 step）与执行顺序保持原样。

## 10. assistant 自然语言消息保留率

- A 组 agent_message 4,500 条 → episodes.jsonl conversation 100% 逐字保留；
  作为 assistant text 目标出现在对应 turn（与 tool call 同轮时合并为一个输出）。
- observed/why/plan 结构化标签：**v2 生成 0 条合成认知标签**（旧 reasoning.jsonl 的
  因果切分产物不再进入监督；教师公开消息即全部监督文本）。

## 11. 视觉对齐质量

核心变更：**放弃"评测器录像帧索引"方案，改用教师实际收到的图像**。

| 检查 | 结果 |
|---|---|
| 教师图像来源 | launch 3,147 + result 内嵌 51,584 = **54,731 个 key 机会**（turn 级去重后 52,814 resolvable 引用） |
| views/metadata.csv 解析成功率 | **52,814 / 52,814 = 100%**（0 unresolvable） |
| 视觉对齐 verified | **35,232 / 35,232 turns = 100%** |
| 误用第 0 帧 | **0**（机制已删除） |
| 未来 observation 泄漏 | **0**（observation_item_id 属于上一轮 result，构造上不可能同轮） |
| 执行前/执行后混淆 | 消除：obs echo 标注"下一决策输入"；图像 = result 原文内嵌 payload |
| 图像陈旧度 gap 分布 | g0 15,669 / g1 7,767 / g2 4,188 / g3 2,384 / g4 1,464 / g5+ 2,712 / launch 首轮 1,048 |

gap 说明：codex 每轮全量重发上下文（median input 1.45M tokens），所以"最近返回的图像"就是
教师该轮真实看到的视觉；无新图轮次携带旧图并记录 `observation_turn_gap` 与逐字 evidence。
若训练希望严格新鲜视觉，可按 gap≤K 过滤（分布如上，g0+g1=66.4%）。

## 12. Tier 1 / Tier 3 / Excluded 数量

| 层 | 数量 | 定义 |
|---|---:|---|
| **Tier 1** 完整多模态 | **34,633** | 指令+已验证图像+完整历史+逐字 assistant 输出+真实 receipt |
| **Tier 2** | 0 | carry-over 方案下无"无图"决策轮；如需按 gap 严格筛选见 §11 |
| **Tier 3** 弱监督 | 599 | receipt 未知：595 个 episode 末仍在运行的调用 + 4 个 receipt 无法判定（ok=null×2、request_error×2）；保留原文，不作强监督 |
| **Excluded** | 0 turn | 无（invalid-args/空输出为 0；595 条"仍在运行"作为 excluded 事件记录而非 turn） |

## 13. Part B 泄漏审计

- 输出仅从 authoritative split 的 A 侧 1,049 个 episode 读取；
  B episodes in output = **0**（audit B_isolation_pass=true）。
- episode_reconciliation.jsonl 每行 official_split=A；无重复 episode 记录；
  train/val 按 episode 切（52 val / 997 train），同一 episode 的 turn 不跨集。
- B 的 trace/video/views 未被读取、未参与任何标签、统计或过滤决策。

## 14. 训练输入与实际 rollout 接口一致性

- 工具名核对：6 个实际使用工具全部 ∈ interface.json（unknown_tools_used=[]）。
- 角色结构：真实 Qwen3-VL-4B-Instruct processor 渲染实测（render_check.py，episode
  s0_l014_stack_blocks 前 4 turn）：
  `system → user(3 图+Task) → assistant{"name":"measure",...} → user<tool_response>(receipt+图) → …`
  assistant 逐字出现（verbatim present: True），tool result 全部在 tool/tool_response 块内。
- tool result 不会进入 assistant target：audit `turns_with_tool_result_inside_assistant_output=0`。
- 教师完整 system prompt（PROMPT.md，228 种，单份最长 ~37K chars）存于
  `data/agent_sft_v2_A/prompts.jsonl`，episodes 用 prompt_text_sha8 引用。
- 30 集人工检查：**30/30 PASS**，10 项检查/集（字段完整、observation 先于输出、图像可解析、
  对齐已记录、arguments 逐字、receipt 在位、result_texts 非空、tier 一致、无 result 混入 assistant）。
  覆盖 5 类目×成败、5–102 turns、长/短 episode、多子动作、assess 收尾（明细在运行日志）。

## 15. 数据文件与体量

```text
data/agent_sft_v2_A/
  episodes.jsonl               91.4 MB  1,049 集（完整线性 conversation，逐 event 可溯源）
  turns.jsonl                 166.5 MB  35,232 turn（训练主表）
  episode_reconciliation.jsonl 0.38 MB  1,049 行对账
  excluded_samples.jsonl       0.08 MB  595 条（episode 末仍在运行的调用）
  manifest.json                          版本/来源/隔离/统计
  prompts.jsonl                8.5 MB   228 种教师原始 prompt
  samples_preview.jsonl                  30 集代表性 turn
```
磁盘：30TB SFS 现有 953G 可用；views/ 37G 已就位（40/40 tar）；未复制任何视频/缓存。

## 16. 尚未解决的问题 / 需人工确认

1. **595 个 ok=null 调用**：评测器即刻终止造成，结构上无 receipt；已按 excluded 记录。
   若要回收，需在评测侧提前收尾（超出本任务边界）。
2. **教师 prompt 体积**：单份 ~37K chars；SFT 时需决定注入多少（建议：完整 interface.json +
   精简规则段；完整 PROMPT.md 已 sidecar 备查，未强塞进训练样本）。
3. **图像 token 预算**：一 turn 最多 5 图（measure 作物+相机帧）；Qwen3-VL 336px 下需在
   dataloader 决定降采样/裁剪策略——v2 只存 key 与证据，不动像素。
4. **g5+ 的 2,712 个 turn**：视觉上下文较陈旧（教师 receipt 有 steps_used/obs echo 补偿）。
   训练时可按 gap 过滤，分布已在 §11。
5. **Tier2 为空**是有意设计（carry-over）；若评审认为携带图不应算"可靠视觉监督"，
   把 `observation_turn_gap>0` 的 19,515 个 turn 降级为 Tier2 即可（计数已备好）。
6. 教师隐藏 CoT 官方加密未公开——公开消息即全部文本监督，无任何合成推理。
7. 建议的下一步（不在本任务内）：训练侧 dataloader（turns.jsonl → chat template 实例）、
   loss 只打在 assistant 块、Tier3/gap 过滤开关。

## 结论：SFT 准入判定

**达到准入标准。** 隔离（B=0）、完整性（0 重复/0 缺字段/0 配对断裂）、视觉因果（0 泄漏/
0 第 0 帧/100% 解析）、接口一致（0 未知工具/0 角色错置/真实模板渲染通过）四项硬门禁全绿；
35,233 个 turn 中 34,633 个为 Tier1 强监督。遗留项全部有记录、可追溯、不阻塞训练。
