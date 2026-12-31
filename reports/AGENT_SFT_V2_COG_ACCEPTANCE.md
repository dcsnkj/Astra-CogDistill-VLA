# 认知监督修复验收报告（v2-cognition-2）

日期：2026-11-17
主机：notebook-a3c4（8×910B3，独立使用）；notebook-pb-3 上的 **V2 训练全程未被触碰**（同期 step 3,640/10,000）。

---

## A. 数据修复

### A.1 修改的文件

| 文件 | 作用 | 变更 |
|---|---|---|
| `src/build_agent_sft_v2_cog.py` | 认知标注生成 | 重写（修复四个根因） |
| `src/verify_cog.py` | 独立验证 | 重写：用**独立**状态推导，不复用生成逻辑 |
| `src/precheck_cog.py` | 训练前数据检查 | 加路径回退；修复引用解析 bug |
| `src/check_gradients_cog.py` | 梯度贡献验证 | 新增 |
| `src/diag_cog_defects.py` | 缺陷定位 | 新增 |
| `src/probe_visible_state.py` | 证据可见性探测 | 新增 |
| `src/spotcheck_cog.py` | 100 条分层抽查 | 新增 |
| `data/agent_sft_v2_A_cog/*` | sidecar | 重新生成（未改 V2 数据） |

**V2 文件零改动**：`data/agent_sft_v2_A/*`、`src/agent_sft_v2_{dataset,train,view_index}.py`、V2 run 目录与 checkpoint 均未修改。

### A.2 修复的四个根因

| 问题 | 根因 | 修复 |
|---|---|---|
| A. Feedback/Why 矛盾 2,984 条 | `why_text` 只看 substep 的 `ok`，完全忽略 `stopped` 与顶层 `ok=false`，于是"被中止的执行"被写成"succeeded" | 引入显式状态分类 `success / partial / failed / stopped / unknown`，Feedback 与 Why **共用同一状态**，Why 按状态分支，结构上不可能再矛盾 |
| B. Observed 57.1% UNKNOWN | 只把教师 `arguments.evidence` 当证据；教师没写字就判 UNKNOWN | 分层证据：教师原文 > measure 点坐标(xyz) > 机械臂状态(tcp/gripper/gap) > 子步双臂到达精度。证据窗口扩展到**最近 4 轮**（V2 上下文里模型确实能看到） |
| C. Plan 100% 复述 Action | 只输出工具名与步数 | 改为 `goal — 子目标 — 策略 — 成功判据`，由真实动作动词、臂别、步序、任务指令推导 |
| D. Why 固定模板 | 单一成功句式 | 按状态分五种分支，并引用具体失败原因 / 被中止的子步 / 当前子目标 |

### A.3 关键改进指标（修复前后）

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| Observed 有证据覆盖 | 42.9%（15,109） | **86.2%（30,378）** |
| Observed UNKNOWN | 57.1%（20,123） | **13.8%（4,854）** |
| Feedback/Why 逻辑矛盾 | **2,984** | **0** |
| Plan 纯复述 Action | **100%（35,232）** | **0** |
| Plan 缺 goal/subgoal/success-check | — | **0** |
| Feedback 引用未来轮 | 0 | **0** |
| Observed 引用当前 Action 之后 | 0 | **0** |
| Observed 超出可见历史窗口 | — | **0** |
| Observed 数字无依据（编造） | — | **0** |
| Status 与原始回执不符 | — | **0** |

Observed 证据构成：教师原文 15,109 / 子步双臂 12,099 / measure 坐标 3,092 / 机械臂状态 78 / 仅图像 4,854。

**UNKNOWN 未被人为压低**：剩余 4,854 条（13.8%）是「有图像但该轮及前 4 轮工具结果里确实没有任何可描述文本状态」的样本，按规则保留 UNKNOWN 并记录 `unknown_reason`。

### A.4 抽查结果（90 条，10 类）

覆盖：首轮 10、成功后 10、失败/中止后 10、部分成功后 10、需重规划 10、证据丰富 10、UNKNOWN 10、复杂多阶段 10、原先矛盾样本 10。
（`multi_call` 类为 0：V2 数据本身不存在单轮多工具调用的 turn，属数据属性而非缺陷。）

抽查中发现并已修复的 3 个具体问题：
1. Observed 把更早轮的状态说成 "last executed motion" → 改为显式标注来源轮次（如 "the tool result of t2"）；
2. `measure` 无 substep 时 Feedback 出现 "None of None substeps" → 改为 "ok=false，无子步明细"；
3. Why 出现 "uses `measure` to gather information with `measure`" 重复 → 改写措辞。

报告：`reports/COG_SPOTCHECK_100.md`

---

## B. Loss 实现

### B.1 精确定义

```
L_total = L_action
        + λf·L_feedback + λo·L_observed + λw·L_why + λp·L_plan
λf = λo = λw = λp = 1.0        （命令行显式参数，写入 start 事件与 checkpoint config）
```

每一项是**该项自身有效 token 上 CE 的均值**（token 归一化），不是把五类混进一个大 CE。
因果位移已正确实现：位置 t 的标签由 `logits[t-1]` 预测。

| Loss | 计算范围 |
|---|---|
| L_feedback | `<feedback>…</feedback>` 内的 token |
| L_observed | `<observed>…</observed>` 内的 token |
| L_why | `<why>…</why>` 内的 token |
| L_plan | `<plan>…</plan>` 内的 token |
| L_action | `<plan>` 结束后至目标末尾：**教师原始 text + 原生 tool-call 模板 token** |

### B.2 梯度贡献实测（真实 forward/backward）

| Loss | tokens | loss | LoRA grad_norm |
|---|---:|---:|---:|
| L_feedback | 24 | 5.6875 | 1.79e+01 |
| L_observed | 32 | 4.2812 | 1.08e+01 |
| L_why | 77 | 2.4688 | 3.66e+00 |
| L_plan | 62 | 2.3125 | 4.57e+00 |
| L_action | 178 | 1.6328 | 2.93e+00 |

组合 `L_total = 16.375`，与其五项之和 16.37 吻合，grad_norm = 2.70e+01。
**五类均有非零梯度**，无整类 span 被 `-100` 屏蔽，无 NaN/Inf → `GRADIENT VERDICT: PASS`

### B.3 V2 Action 监督保护

- 原始 `assistant_output.text` 与 native tool_call 原样保留在目标末尾（201 抽样逐字 `endswith` 断言通过）；
- 认知文本不进入 action span，不污染 Action 分母；
- `L_action` 保持 V2 的 token 均值口径，仅作用域限定在 action span。

---

## C. 训练配置（与 V2 完全一致）

| 项 | 值 |
|---|---|
| 卡数 / 进程 | 8 卡单机，`torch.distributed.run --nnodes=1 --nproc_per_node=8` |
| world_size | **8** |
| micro_bs / accum | 1 / 2 |
| Global batch | **8 × 1 × 2 = 16** |
| 模型 | Qwen3-VL-4B-Instruct，BF16 |
| LoRA | r=32, α=64, dropout=0.05，仅 `.language_model.`，**252 模块 / 66,060,288 / 1.47%** |
| Vision tower | 冻结 |
| Optimizer | AdamW，lr 5e-5，wd 0.01 |
| Scheduler | Cosine，warmup 300，clip 1.0 |
| max_seq_len | 8192 |
| 总步数 / 保存 | 10,000 / 每 2,500 |
| 输出目录 | `work_20261117/astra_agent_sft_v2_cog_8gpu` |
| OBS | `obs://<BUCKET>/astra_agent_sft_v2_cog_8gpu` |

---

## D. 8 卡 Smoke Test（实际执行）

`world=8, micro_bs=1, accum=2, global_batch=16`，8 个 optimizer steps 真实完成：

| step | loss | gnorm | feedback | observed | why | plan | action |
|---:|---:|---:|---|---|---|---|---|
| 6 | 14.75 | 24.80 | 6.66/29 | 2.77/29 | 3.02/50 | 2.27/78 | 0.10/100 |
| 7 | 14.06 | 26.77 | 5.22/30 | 2.36/26 | 2.86/66 | 2.52/71 | 1.09/105 |
| 8 | 13.75 | 30.45 | 5.00/38 | 3.52/26 | 2.56/72 | 2.52/72 | 0.16/48 |

（格式：loss/tokens；五类每步均存在，`skipped_overlong=0`，无 NaN/OOM/挂起）

- 每步保存事件：`save step=8 bytes=264320456 obs_ok=true obs_files=8`
- checkpoint 内容：`adapter_model.safetensors`、`adapter_config.json`、`optimizer.pt`、`scheduler.pt`、`trainer_state.json`、`rng_state/torch.pt`、`training_config.yaml`、`data_manifest.json`
- **重载验证 PASS**：504/504 张量非零，`global_step=8`，λ 四项均记录为 1.0，adapter 成功挂载并跑通 forward（logits `(1,32,151936)`）

说明：gnorm 20–30 高于 V2 的 ~2.7，因为 L_total 是五项均值之和（约 5 倍量级）；`clip_grad_norm=1.0` 与 V2 相同，梯度方向被同样归一化。

---

## E. 正式训练

**未启动。** 原因：你在上一轮明确要求「smoke 测试完先不要训练，等我检验后再允许提交训练」。本轮任务定位为「完成 8 卡训练准备」。

已就绪，检验通过后可直接执行：

```bash
# 在 8 卡空机器（当前 notebook-a3c4 全空）上：
bash /home/ma-user/work/liwenhao/<WORKSPACE_ID>/Astra-CogDistill-VLA/scripts/smoke_cog_8gpu.sh
# 正式训练：同一脚本去掉 --smoke-steps、--save-steps 改 2500、--keep-local 0
```

启动前置条件核对（任务 §十 十条）：

| # | 条件 | 状态 |
|---:|---|---|
| 1 | V2 数据与划分不变 | ✅ 32,681 / 997+52，episode 集合逐字相同 |
| 2 | sidecar 全量生成 | ✅ 35,232 条 |
| 3 | Feedback 与 Why 无矛盾 | ✅ 0 |
| 4 | Observed 尽量利用真实证据 | ✅ 86.2%（余 13.8% 有记录原因） |
| 5 | Plan 有真实子目标与策略 | ✅ 0 复述、0 缺项 |
| 6 | Future leakage 检查 | ✅ 0 |
| 7 | 五类 Loss 真实参与优化 | ✅ 五项梯度实测非零 |
| 8 | V2 Action supervision 保持 | ✅ 原文与 tool-call 原样 |
| 9 | 8 卡 Smoke 通过 | ✅ world=8, gb=16, 保存+重载通过 |
| 10 | Global batch=16，10,000 步 | ✅ 已配置 |

**仍需你确认后才启动**：① 四类认知标注的内容质量是否符合你的预期；② Observed 采用「可见历史窗口（最近 4 轮）」作为证据边界是否可接受。

---

## F. 遗留与限制

1. **剩余 4,854 条 Observed=UNKNOWN**：该轮及前 4 轮工具结果中确实无文本状态，图像本身无自动描述能力。若需要提升，只能引入视觉描述模型（会引入模型生成的标签，需另行评估）。
2. **推理输出顺序（Feedback→Observed→Why→Plan→Action）**：本轮 smoke 仅 8 步，模型尚未学会新格式，该检查需在正式训练后再验证，当前标记为 **未验证**，不宣称通过。
3. `multi_call` 抽查类为空：V2 数据不存在单轮多工具调用。
