# 数据划分说明（Seed / Layout / Case 清单）

本文档说明 Astra-CogDistill-VLA 实验中 **训练集（Part A）与测试集（Part B）是如何划分的**，
并列出给外部评测使用的具体 case。

---

## 一、Seed

**全部数据集只使用 `seed 0`（`s0`）。**

2,092 个 episode 的 ID 格式统一为 `s0_l<NNN>_<task>`，
例如 `s0_l042_organize_table` = seed 0 / layout 42 / 任务 organize_table。

> RoboDojo 公开版本只发布 seed 0。若要做「未见 seed」的最终测试，
> 必须重新运行仿真生成新数据，公开数据中不存在其他 seed。

---

## 二、划分原则

RoboDojo 的一个 seed 包含 **56 个固定布局（layout_id 0–55）**，
每个布局上跑 42–54 个不同任务，构成 2,092 个 `(task, layout)` 组合。

划分按以下三个条件同时满足：

| 条件 | 目标 | 实际达成 |
|---|---|---|
| 1. episode 数均衡 | 两边接近 | **1,048 / 1,044** |
| 2. 成功率相同 | 避免难度偏差 | **0.5434 / 0.5434**（逐位相同）|
| 3. 五维度分布对齐 | 每类能力都有覆盖 | Generalization/Long-Horizon/Memory/Open/Precision 两边一致 |

**切分单位是 `(task, layout)` 组合，不是 `layout_id`。**

已验证：

```
总 (task, layout) 组合 : 2092
  只在 Part A           : 1048
  只在 Part B           : 1044
  跨 A 和 B             : 0        ← 无泄漏
```

同一 `(task, layout)` 组合的所有 episode 必然落在同一侧。

---

## 三、Part A（训练集，1,048 episodes / 56 个 layout）

| Layout | Episode 数 | Layout | Episode 数 | Layout | Episode 数 | Layout | Episode 数 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 28 | 14 | 28 | 28 | 13 | 42 | 15 |
| 1 | 36 | 15 | 22 | 29 | 15 | 43 | 16 |
| 2 | 22 | 16 | 30 | 30 | 16 | 44 | 13 |
| 3 | 29 | 17 | 28 | 31 | 11 | 45 | 16 |
| 4 | 28 | 18 | 22 | 32 | 17 | 46 | 15 |
| 5 | 28 | 19 | 23 | 33 | 20 | 47 | 13 |
| 6 | 27 | 20 | 22 | 34 | 13 | 48 | 15 |
| 7 | 31 | 21 | 31 | 35 | 14 | 49 | 15 |
| 8 | 26 | 22 | 31 | 36 | 11 | 50 | 1 |
| 9 | 27 | 23 | 29 | 37 | 11 | 51 | 2 |
| 10 | 27 | 24 | 25 | 38 | 12 | 52 | 1 |
| 11 | 20 | 25 | 19 | 39 | 13 | 53 | 1 |
| 12 | 34 | 26 | 19 | 40 | 10 | 54 | 1 |
| 13 | 27 | 27 | 17 | 41 | 10 | 55 | 2 |

**Layout 0–49** 为主体；**Layout 50–55** 是 refill（官方把 16 条 unstable episode 的布局替换为 50 之后的编号）。

---

## 四、Part B（测试集，1,044 episodes / 55 个 layout）

| Layout | Episode 数 | Layout | Episode 数 | Layout | Episode 数 | Layout | Episode 数 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 26 | 14 | 26 | 28 | 16 | 42 | 14 |
| 1 | 18 | 15 | 32 | 29 | 14 | 43 | 12 |
| 2 | 32 | 16 | 24 | 30 | 14 | 44 | 17 |
| 3 | 24 | 17 | 25 | 31 | 18 | 45 | 14 |
| 4 | 25 | 18 | 32 | 32 | 12 | 46 | 14 |
| 5 | 26 | 19 | 31 | 33 | 10 | 47 | 16 |
| 6 | 27 | 20 | 32 | 34 | 17 | 48 | 14 |
| 7 | 23 | 21 | 23 | 35 | 14 | 49 | 15 |
| 8 | 26 | 22 | 23 | 36 | 17 | 50 | 2 |
| 9 | 27 | 23 | 24 | 37 | 17 | 51 | 1 |
| 10 | 27 | 24 | 29 | 38 | 18 | 52 | 2 |
| 11 | 34 | 25 | 11 | 39 | 17 | 53 | 1 |
| 12 | 20 | 26 | 11 | 40 | 20 | 54 | 1 |
| 13 | 27 | 27 | 13 | 41 | 19 | | |

---

## 五、推荐的 8 个评测 Case

每个 case 建议跑 3 trials，共 24 次 rollout。

| # | episode_id | Task | Layout | 维度 | 教师结果 | 步数 |
|---|---|---|---|---:|---|---:|
| 1 | `s0_l042_organize_table` | organize_table | 42 | Long-Horizon | fail | 73 |
| 2 | `s0_l013_pack_objects_into_box` | pack_objects_into_box | 13 | Generalization | fail | 61 |
| 3 | `s0_l001_pour_balls_into_vase` | pour_balls_into_vase | 1 | Precision | fail | 32 |
| 4 | `s0_l032_insert_tubes` | insert_tubes | 32 | Precision | fail | 33 |
| 5 | `s0_l034_classify_objects_by_language` | classify_objects_by_language | 34 | Open | fail | 64 |
| 6 | `s0_l018_put_bottles_into_dustbin` | put_bottles_into_dustbin | 18 | Long-Horizon | fail | 52 |
| 7 | `s0_l035_pick_from_conveyor_by_image` | pick_from_conveyor_by_image | 35 | Open | fail | 77 |
| 8 | `s0_l016_classify_objects_by_language` | classify_objects_by_language | 16 | Open | **success** | 35 |

### 为什么这样选

- **不挑最容易、也不挑纯失败**：筛选标准是「教师成功率 0.25–0.65」的中等难度任务。
  太简单的谁都能过、太难谁都不过，都测不出模型差异。
- **第 8 个必须是成功样本**：前 7 个教师都失败，如果模型全败，
  无法区分「模型不行」和「这个 case 本来就做不出来」。
  第 8 个教师成功，模型若也能成功，说明基础能力保住了。
- **Memory 维度未选**：该维度教师成功率 93%（137/148），
  多数任务教师 SR=1.00，测不出学生差异，浪费评测额度。

---

## 六、⚠️ 划分的已知局限

**同一 `layout_id` 下的物体摆放是相同的，只是任务指令不同。**

举例，`layout 0` 下：

| 分到 Part A（训练） | 分到 Part B（测试） |
|---|---|
| `s0_l000_align_blocks` | `s0_l000_arrange_largest_number_random` |
| `s0_l000_build_tower` | `s0_l000_fill_egg_holder` |
| `s0_l000_organize_table` | `s0_l000_pack_objects_into_box` |
| `s0_l000_pour_balls_into_vase` | `s0_l000_put_bottles_into_dustbin` |

因此本划分保证的是：

- ✅ **无任务级泄漏**：测试的 `(task, layout)` 组合在训练中从未出现
- ⚠️ **有布局级共享**：测试场景的物体位置、相机视角在训练中见过

**结论表述应为**：「跨任务组合的泛化」，**不是**「未见场景的泛化」。

若要最严格的场景泛化测试，需按 layout 家族重新切分
（例如 Part A 用 layout 0–37、Part B 用 38–55），但那需要重新训练全部模型。

---

## 七、给评测者的模型配置

| 组 | adapter 路径 | mode | 说明 |
|---|---|---|---|
| **A** | `checkpoints/action_shard0` | `action` | 只学动作（对照组） |
| **B** | `checkpoints/cog_shard4` | `cognitive` | 认知蒸馏（核心组） |
| Zero（可选） | `none` | `action` | 未微调基线 |

**如果额度只能跑一组，跑 B** —— 它是本实验的核心假设。

---

## 八、每次 rollout 要记录的字段

| 字段 | 说明 |
|---|---|
| `episode_id` | 上表 8 个之一 |
| `model` | zero / A / B |
| `trial` | 1 / 2 / 3 |
| `outcome` | success / fail（官方 evaluator 判定） |
| `score` | 0–1 部分分 |
| `take_action_cnt` | 实际执行动作数 |
| **`n_failed_calls`** | 工具返回 `ok=false` 的次数 |
| **`repeated_action_streak`** | 连续输出相同 `command` 的最长步数 |

后两个字段直接对应研究假设：

- **失败调用次数** → 模型是否更早意识到出错
- **重复动作连击** → 是否「卡在原地抽搐」（本研究的原始动机）

---

## 九、对比基准

| 任务 | 教师 SR | 教师平均步数 |
|---|---:|---:|
| organize_table | 0.32 | 51 |
| pack_objects_into_box | 0.25 | 50 |
| pour_balls_into_vase | 0.36 | 25 |
| insert_tubes | 0.46 | 28 |
| classify_objects_by_language | 0.60 | 41 |
| put_bottles_into_dustbin | 0.36 | 37 |
| pick_from_conveyor_by_image | 0.56 | 49 |
| **全部 Part B** | **0.5434** | — |

这些是 GPT-6 Astra 的真实实绩（官方表）。

**学生模型是离线蒸馏，不可能超过教师**，合理期望 **0.2–0.4**
（通常比教师低 20–30 个百分点）。

---

## 十、重要提醒

1. **所有 case 都是 Part B**，模型从未见过这些 `(task, layout)` 组合。
2. **不要用 Part A 的 episode**（训练集，结果无效）。
3. **留出集结果属内部对照**，不能宣称是官方 RoboDojo 成绩
   —— seed 0 是已公开的评测集。
4. 如果某个 case 跑出 **SR=0 但步数很多**（100+ 步），说明模型在无效循环。
   这是有价值的负面结果，**请如实记录，不要重跑到"看起来正常"**。
