# Astra-CogDistill-VLA 当前进展与可信度评估

审计日期：2026-11-14  
审计范围：pb-1 当前代码、manifest、训练日志、checkpoint 配置、离线评测产物与项目报告。未重跑训练、推理或 RoboDojo 闭环评测；未读取或引用 reports/CONTAMINATED_OLD/。

## 一、项目现状速览

A、B、R 三组各 4 个 shard 均已完成 900 步，训练数据隔离与 A/B 训练配置基本符合设计。B 在当前 50 条离线 step 样本上的 command、phase 和工具错误检测指标较好，但样本实际仅覆盖 7 个 episode、2 个 layout，尚不能证明任务级泛化。R 组的 observed/why/plan 在训练 target 构造时被序列化器丢弃，且训练 prompt 与评测 prompt 不一致，因此不能认定已完成推理蒸馏。真实闭环 SR 仍待 NVIDIA/Isaac Sim 环境验证。

## 二、六项独立核验

| 核验项 | 结论 | 原始证据与判断 |
|---|---|---|
| 1. 训练是否真在 Part A | ✅ 通过 | data/manifests/steps_all.jsonl：A 34,637 行，其中 supervise/action/parsed 过滤后 21,660 行、1,047 个 episode。src/train.py:149-155 显式 split_partition=["A"]；src/dataset.py:84-98 再按 episode 做 5% 内部验证，52 个 episode 对应剔除 1,060 行，得到 n_train=20,600。12 个训练日志的 start 记录均为 n_train=20,600。 |
| 2. 评测是否真在 Part B | ✅ 通过（隔离成立） | src/evaluate.py:110-115 显式 split_partition=["B"]。evalB_zeroshot_preds.json、evalB_action_preds.json、evalB_cog_preds.json 和 final_eval/eval_reasoning_preds.json 各 50 条预测逐条回查 steps_all.jsonl，全部属于 B，A 侧 0 条。注意 StepDataset 的 val_ratio=0 即使设置为 0 仍至少留出 1 个 episode，实际排除 s0_l009_fasten_screws 的 20 条；因此评测池为 21,305，而 B 侧过滤后原有 21,325 条。 |
| 3. A/B 是否只差 mode | ✅ 基本通过 | scripts/train_action_sft.sh:7-11 与 scripts/train_cognitive.sh:8-12 的训练超参一致：bs=4、accum=4、900 steps、img_size=336、max_len=1024、lr=1e-4、workers=0、相同 frame cache；预期差异为 mode、NPU 和输出目录。configs/action_sft.yaml 与 configs/cognitive_distill.yaml 的 backbone、LoRA、数据、优化器参数一致，认知权重分别为 0 与 1.7。重要限定：训练脚本没有加载 YAML；实际运行由 shell CLI 和 src/train.py 默认参数决定，YAML 只是配置说明。 |
| 4. 是否完成 900 步 | ✅ 通过 | A shard_0-3、B shard_4-7、R shard_0-3 共 12 个目录，每个 train.log 均有 step=900、event=done/steps=900，且 run_summary.json 的 steps=900。A 日志最终 loss：0.34369/0.33183/0.33785/0.34226；B：0.22540/0.20452/0.21231/0.21353；R：0.31063/0.30573/0.31505/0.28491。常规 shard 的 step900 loss 在第 54 行、done 在第 56 行；B shard_7 因重启多一段日志，最终 step900 在第 64 行、done 在第 66 行。shard_7 第一次运行只到 160 步，之后重新启动并完成 900 步。 |
| 5. n=50 是否足够 | ❌ 不足以支撑强泛化结论 | 三组各 50 条预测都只有 7 个唯一 episode、7 个 task、2 个 layout。Generalization、Long-Horizon、Memory 各 10 条均来自单个 layout 0 episode；Open 只覆盖 2 个 episode；Precision 只覆盖 2 个 episode。src/evaluate.py:116-125 是每个 category 直接取前 10 行，并非随机或按 episode/layout 平衡抽样。真实命令类别也只覆盖 4/6 类：move_ee 18、gripper 15、move_delta 14、hold 3；home、move_joints 未出现。 |
| 6. R 的 observed/why/plan 是否生效 | ❌ 未生效 | src/dataset.py:183-196 虽从 reason manifest 读取 extra 字段，但 cognitive_to_json（第 68-73 行）只序列化 phase/failure_detected/failure_type/correction，observed/why/plan 被直接丢弃；本次直接调用序列化函数也复现了字段丢失。另：dataset.py:178 后又在 202-218 行重建并覆盖 prompt，reasoning 模式落入 action-only 分支；而 evaluate.py 使用 build_prompt 的 reasoning prompt。evaluate.py:157 对 reasoning 也只分配 64 个 max_new_tokens，评测代码没有对 observed/why/plan 计分。final_eval/eval_reasoning_preds.json 中三个字段均为 0/50。故 R 现有结果不能证明 reasoning distillation。 |

### 训练日志和 checkpoint 复核补充

- 三组所有 shard 的日志 start 字段均记录 mode、n_train=20,600、total_steps=900、bs=4、accum=4、LoRA 模块数 252。
- A cognitive loss weight=0；B=1.7；R=0.5。训练日志与 run_summary 均证明最终 900 步已经结束。
- 三组 checkpoint 的 adapter_config 均指向 models/Qwen3-VL-4B-Instruct，r=32、alpha=64、dropout=0.05，语言塔七类 projection/MLP 模块目标相同；每个 adapter_model.safetensors 约 252.08 MiB。
- 训练是独立 shard 训练，不是 DDP。正式离线评测实际只使用 A shard_0、B shard_4、R shard_0；没有使用四 shard ensemble。
- reports/verify_reasoning.json 中 R checkpoint 的 logit max difference 样例为 13.21875–14.71875，说明 adapter 不是空操作；这只能证明权重加载有效，不代表 reasoning 字段确实参加了训练。

## 三、数据与结果真实性评估

### 3.1 数据隔离：step manifest 层面干净，但原始 episode 分母需要统一

对 data/manifests/steps_all.jsonl 逐行统计：

| 项目 | Part A | Part B | 总计 |
|---|---:|---:|---:|
| step 行数 | 34,637 | 34,091 | 68,728 |
| supervise=true | 23,412 | 22,951 | 46,363 |
| action 非空且 parsed | 21,660 | 21,325 | 42,985 |
| 唯一 episode | 1,048 | 1,044 | 2,092 |
| failure_detected=true | 8,629 | 8,346 | 16,975 |
| correction 非空 | 4,853 | 4,707 | 9,560 |

A/B 的 episode ID 交集为 0，(task, layout) 组合交集为 0。训练实际可用样本再经过 Part A 内部 5% episode holdout，得到 20,600 条，与所有训练日志完全一致。该部分是可信的。

不过，项目不同数据统计文件的分母并不相同：
- reports/data_audit_raw.json 记录原始划分 A/B 各 1,049 episodes，合计 2,098；reports/data_audit.md 第 13-16 行也记载原始 2,100 条中排除 2 条。
- DATA_SPLIT.md 第 22-44 行与 steps_all.jsonl 实际一致，只有 2,092 个 task-layout episode（A=1,048、B=1,044）。
- TRAINING_METHOD.md 第 151-155 行写 A=1,047、B=1,044，实际上 A=1,047 更接近解析动作可用 episode 数，不应和原始 episode 数混称。
- 当前 step manifest 相比原始 split 计数少 1 个 A episode、5 个 B episode；本次没有找到这些 episode 未进入 step manifest 的完整逐项原因。不能把两套分母直接混用。

教师 SR=570/1,049=0.5434、mean score=0.6213 来自原始 Part B 统计；当前学生 step manifest 的 B 侧只有 1,044 个 episode，其中成功 570，按 manifest 计算为 570/1,044=0.5460，平均 score 约 0.6242。教师基准和学生 step 样本并非完全相同的 episode cohort。建议补一张原始 episode ID → trace → step manifest → 可监督样本的缺失清单，再决定是否在同一 cohort 上重算教师基准。

### 3.2 Part B 评测池：无 A 泄漏，但代码多排除了一个 B episode

OFFLINE_RESULTS_CLEAN.md 第 24-27 行写评测池 21,305 条，数字可以由当前代码复现：
- B 侧 action/supervise/parsed 过滤后是 21,325 条；
- dataset.py 第 90-98 行的 nval=max(1, int(len(eps)*val_ratio)) 在 val_ratio=0 时仍至少抽 1 个 episode；
- is_val=False 因而把 s0_l009_fasten_screws 的 20 条 B 样本剔除，留下 21,305 条。

所以“21,305 条全是 B”成立，但这不是完整的全部可用 B 样本。建议评测专用 Dataset 让 val_ratio=0 真正代表不切验证集，避免隐式少测一个 episode。

另外，DATA_SPLIT.md 第 121-140 行已明确：同一 layout 的物体摆放和相机视角会跨 A/B 共享。当前划分证明的是未见 (task, layout) 组合，不是未见 layout 或未见场景泛化。

### 3.3 A/B 对比控制：设计基本公平

训练脚本和实际日志显示，A/B 用相同 backbone、LoRA 结构、训练样本数、训练步数、batch、图像尺寸、序列长度、学习率和优化器。两组主要实验变量是 action-only 与 cognitive+action 的监督模式/目标字段，NPU 分配与输出路径不同是执行差异。

但 YAML 并非运行时配置入口；复现实验必须以 shell 命令和 src/train.py 默认值为准。建议将最终实际参数写入每个 run_summary，而非只维护一份未被加载的 YAML。

### 3.4 当前评测结果：方向积极，但证据不足以作强结论

干净评测结果（单 shard、n=50）：

| 指标 | Zero-shot | A | B | R |
|---|---:|---:|---:|---:|
| action JSON 可解析率 | 0.10 | 0.96 | 1.00 | 1.00 |
| command accuracy | 0.02 | 0.60 | 0.70 | 0.66 |
| phase accuracy | 0.00 | N/A | 0.58 | 0.56 |
| failure F1 | 0.00 | N/A | 0.8387 | 0.7879 |

解释边界：
1. A 组没有 phase/failure 输出字段，评测代码对缺失字段不会计入混淆矩阵。因此 A 的 phase=0、failure F1=0 应标为 N/A/未输出，不能当作模型在这些任务上答错。
2. B 的 command 是 35/50，A 是 30/50。逐条配对：A/B 同时正确 25、同时错误 10、只有 B 正确 10、只有 A 正确 5。仅作未考虑 episode 聚类的精确 McNemar 检验，双侧 p≈0.302；且 50 条数据集中在 7 个 episode，不能声称 +0.10 已具备统计显著性。
3. evaluate.py 第 28-55 行的 find_action 只检查输出中能否找到合法 command 对象。因此 JSON 合法率更准确的名称是“动作 JSON 可解析率”，不保证认知块与整个双 JSON 输出都完整合法。
4. command accuracy 只比较 command 名称，不比较 arm、坐标、角度、动作参数或实际执行效果；当前样本也没有覆盖 home、move_joints 两类命令。
5. phase 标签由教师下一动作的 intent 映射而来（label_builder.py 第 97-105 行、TRAINING_METHOD.md 第 92-112 行），测到的是动作意图阶段标签的模仿，不是独立视觉场景理解或长时序阶段推理。
6. failure F1 仅依据显式工具错误/子步失败/stopped 标签。B 的真失败样本在该 50 条中只有 17 条（TP=13、FN=4），不能外推为一般意义的机器人故障诊断能力。
7. correction 字段虽有 9,560 条动作级纠正标签，但当前评测没有 correction accuracy，更没有真实恢复成功率。

因此，当前结果符合“监督格式和命令模仿明显好于 zero-shot、增加认知块后命令准确率有正向趋势”的预期；尚不符合“已经证明全面认知能力迁移/机器人任务成功率提高”的证据标准。

### 3.5 六项目标能力的实际覆盖

| 目标能力 | 当前实际证据 | 审计判断 |
|---|---|---|
| 任务理解 | instruction 被放入 prompt；没有单独的理解标签或指标 | 输入条件具备，能力是否提升尚未证明 |
| 阶段识别 | 由教师动作 intent 映射 phase，B 离线准确率 0.58 | 有监督、有初步指标，但属于动作意图代理标签 |
| 任务规划 | 没有任务级子目标/计划标签与评测 | 尚未实现 |
| 失败检测 | 工具执行明确失败信号；B F1=0.8387 | 有初步离线证据，标签范围较窄 |
| 失败恢复 | 纠正对仅记录下一条非失败动作的 command；没有执行验证 | 有动作级标签，没有证明恢复能力 |
| 动作选择 | 离散 command 模仿，B accuracy=0.70 | 有初步证据，不含动作参数正确性与真实控制效果 |

本轮模型应描述为 Qwen3-VL-4B-Instruct + 语言塔 LoRA 的多模态工具动作策略，而非已具备连续控制能力的完整 VLA。TRAINING_METHOD.md 第 189-218 行说明当前 backbone、LoRA 与冻结视觉塔；第 630-638 行明确本轮只做离线 SFT，没有 RL 或在线更新。

## 四、问题清单（按严重程度）

### P0 — R 组没有实际训练到 reasoning target

**证据：** dataset.py 第 68-73 行的 cognitive_to_json 只固定输出四个认知字段；第 183-196 行传入 observed/why/plan 后这些字段被忽略。第 202-218 行又覆盖 prompt，reasoning 模式变成 action-only prompt。evaluate.py 第 157 行对 reasoning 只给 64 tokens，且没有推理字段评测。最终预测 0/50 出现 observed/why/plan。

**影响：** R 组不是有效的 reasoning distillation 对照，不能把 R 的 0.66 command / 0.56 phase / 0.7879 F1 解释为推理文本蒸馏效果。更准确地说，它是低认知权重（0.5）的 cognition+action 变体。

**修复建议：** 修复序列化器，将可用的 observed/why/plan 显式写进 target；让训练数据真正使用 reasoning prompt；为 reasoning 设单独生成预算；增加字段输出率、字段内容质量和下游指标，再重训并复评 R。注意 reasoning manifest 的 Part A 4,385 条里，observed/why 只有 640 条非空，且 build_reasoning.py 第 56-67 行令 diagnosis 与 observation_evidence 完全相同；标签本身也需要重新定义和抽样质检。

### P1 — 离线评测样本严重集中，缺乏独立 episode 覆盖

**证据：** evaluate.py 第 116-125 行每类取最前 10 条；实际 50 条只来自 7 个 episode、7 个 task、2 个 layout。每个类别内部也高度集中。

**影响：** 结果易被少数轨迹的局部动作分布主导，不能代表 54 个 task 配置或 55 个 B layout。按 step 独立看待还会低估统计不确定性。

**修复建议：** 固定随机种子，按 category × episode × layout 分层抽取；扩大样本到至少数百 step，并保证覆盖更多独立 episode/layout。A/B 必须逐条配对；置信区间或 bootstrap 应以 episode 为聚类单位，而不是把同一 episode 的多个 step 当独立样本。

### P1 — 原始 episode 与学生 manifest cohort 不一致

**证据：** data_audit_raw.json 记 A/B 各 1,049；steps_all.jsonl 实际 A=1,048、B=1,044；训练方法文档又混用 A=1,047。教师基准使用 570/1,049，而学生 step manifest 的 B 侧有 1,044 episodes。

**影响：** 教师与学生不是完全相同的 episode cohort；若不解释缺失样本，基准比较容易被误读。

**修复建议：** 输出 episode 级对账表，列明每条原始 episode 是否有 trace、是否有 step、是否至少有一个 parsed/supervised action，以及排除原因。统一每份指标的分母和 cohort 名称。

### P2 — 任务规划与恢复能力的表述超过当前监督/评测

**证据：** 当前认知字段没有任务级计划结构；correction 是失败后第一条非失败动作的 command；evaluate.py 不评 correction；真实闭环 SR 仍 Pending。closed_loop_blocker.md 第 13-19、34-46、62-71 行明确本机只能做 MockHarness，不可把其执行成功率当真实任务成功率。

**影响：** 不能声称六项能力都已蒸馏，也不能声称机器人任务完成率得到提升。

**修复建议：** 本轮论文/汇报只主张“阶段意图代理标签、显式工具失败检测、离散 command 选择”的初步迁移。规划与恢复应单独补数据定义和评测；任务级结论需外部 NVIDIA + Isaac Sim 闭环验证。

### P2 — 多份进度/比较报告已过期

**证据：** TRAINING_METHOD.md 第 506-533 行仍写 B shard_7 重训中、R 待交付、干净评测待重跑；当前日志已显示全部 12 shard 完成。DELIVERY.md 第 129-150 行仍使用旧 A/B command 0.480/0.580、F1 0.722；comparison.md 第 22、58-73、100-102 行仍出现旧训练行数 40,857 和旧指标。

**影响：** 读者会把历史状态和当前结果混淆。

**修复建议：** 在 DELIVERY.md、comparison.md、TRAINING_METHOD.md 顶部加醒目的“已过期/被 OFFLINE_RESULTS_CLEAN.md 取代”标记；更新当前训练状态、分母和 R 组无效原因。不要恢复引用旧污染结果。

## 五、下一步最优先的三件事

1. **先修 R 组的训练 target/prompt/生成与评测链。** 目前 R 组没有学到预期 reasoning 文本；先用小样本确认 observed/why/plan 真正出现在训练 target 和生成结果中，再进行正式重训。否则三组比较中 R 的研究问题定义不成立。
2. **重做 episode 级分层的干净离线评测。** 从 Part B 选择覆盖更多 task 与 layout 的独立 episode，扩大样本，报告 paired accuracy、episode-clustered uncertainty，并测 command 参数、phase、failure 与 correction；保持 A/B/R 使用相同样本。
3. **用外部 NVIDIA/Isaac Sim 完成闭环验证，并收窄本轮能力主张。** 先按 EVAL_CASES_FOR_GPU.md 的 8 个 case 验证动作接口、真实执行、失败后的恢复轨迹与任务结果；在此之前不报告学生模型 SR。规划能力暂时明确标为未完成，不与现有 phase/failure 指标混称。

## 审计结论

**训练执行层面：A/B/R 均完成 900 步；A/B 数据隔离和训练超参对齐基本可信。**

**模型效果层面：B 相对 A 在当前离线样本上有正向趋势，但样本过度集中，尚无统计稳健性或任务级证据。**

**方法层面：R 的 reasoning 监督路径存在确定性实现错误；任务规划、真实失败恢复、连续动作和闭环 SR 均未得到证明。**

本审计未重跑实验，也未将离线 step 指标表述为任务成功率。
