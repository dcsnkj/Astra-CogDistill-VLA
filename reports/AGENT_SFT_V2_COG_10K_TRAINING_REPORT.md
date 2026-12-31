# Astra Agent SFT v2 + 完整认知监督：10K 训练报告

日期：2026-11-18
项目：`/path/to/workspace/Astra-CogDistill-VLA`
数据集：`data/agent_sft_v2_A`（V2 原始，未改动）+ `data/agent_sft_v2_A_cog`（v2-cognition-2，新增）
本报告只覆盖训练。未执行任何成功率评测或消融实验（对照评测见后续独立报告）。

---

## 1. 模型架构与 LoRA 参数

| 项目 | 值 |
|---|---|
| Backbone | Qwen3-VL-4B-Instruct（`models/Qwen3-VL-4B-Instruct`，未更换） |
| 总参数量 | 4,503,876,096（4.50B） |
| 精度 | BF16 |
| 微调方式 | LoRA，仅语言塔 |
| 视觉塔 | **冻结** |
| LoRA rank / alpha / dropout | 32 / 64 / 0.05 |
| bias | none |
| target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`，且限定 `.language_model.` |
| 实测匹配模块数 | **252** |
| 可训练参数 | **66,060,288**（占 1.47%） |
| 加载方式 | `AutoProcessor.from_pretrained` + `AutoModelForImageTextToText.from_pretrained` |
| Gradient checkpointing | 开启；`use_cache=False` |

上述可训练参数在各次启动的 `start` 事件中均为 66,060,288，与规格逐字一致。

## 2. 数据版本与样本量

| 项目 | 值 |
|---|---|
| 数据版本 | V2 原始 `agent_sft_v2_A`（episodes 1,049 / turns 35,232）+ 认知 sidecar `agent_sft_v2_A_cog`（35,232 条，v2-cognition-2） |
| 训练 Episode | 997（`split_role=train`） |
| 验证 Episode | 52（`split_role=val`，不参与梯度） |
| 训练侧 Tier1 | **32,681**（本轮主训练样本） |
| 训练侧 Tier3 | 572（不作强监督） |
| 验证侧 Tier1 / Tier3 | 1,952 / 27 |
| Episode 划分 | 沿用 V2 原划分，未重新随机切分，train/val 交集 0 |

日志中 `samples=32681` 是**全局**训练样本数；V2 8 卡日志里的 `samples=4086` 是 `rank::world` 分片后的每卡本地切片（32681/8≈4086），不是数据丢失。

## 3. 数据过滤规则

- 只取 `episodes.jsonl` 中 `split_role=train` 的 episode（997）。
- 只取 `quality.tier == "tier1"` 的 turn（32,681）。
- Part B 完全不读取；训练集 `non_A_episodes=0`。
- Tier3 的 572 条不进入强监督目标；其回执内容若出现在后续 turn 的历史上下文中，按真实内容保留，`ok=null` 保持 unknown，未被改写成 false。
- 认知字段无法取证时写 `UNKNOWN` 且该字段不参与 Loss，不删除整条 turn。

## 4. 图像加载方式

- 来源：`data/raw/views/` 的 40 个 WebDataset tar 分片，经 `data/agent_sft_v2_A/view_tar_index.sqlite` 随机读取（索引 108,987 张 PNG / 217,974 tar member）。
- 按 `observation.images` 的**原始顺序**加载全部图像，动态数量（实测 1–12 张，非固定三视角）。
- PIL 转 RGB，保留原始宽高比，使用 Qwen3-VL 原生 image processor，`min_pixels=200704`、`max_pixels=802816`。
- 不解压 tar、不复制图像、不重建 frame cache。
- DataLoader worker 各自持有文件句柄与小型 LRU 缓存；view index 做了 fork 安全（PID 检查后重开 sqlite 连接）。

## 5. Tool Calling 监督方式

- 工具定义来自 `data/raw/interface.json`（7 个工具：goal / observe / measure / step / run / action_status / assess），注入 Qwen3-VL 原生 chat template 的 `tools`。
- 监督目标是 Teacher 当时**真实输出**：`assistant_output.text`（若有）+ 原生 tool_calls；使用模板的 `<tool_call>` / `<tool_response>` 协议，不自行构造 tool-call token，不把工具调用序列化成普通文本 JSON。
- 工具执行结果只作为**后续 turn 的 tool 消息**进入上下文，绝不作为 assistant target。
- 历史上下文：最近 4 个完整决策周期 + 更早历史的确定性结构化摘要（保留工具名、关键参数、回执状态），不做任何生成式改写。

## 6. Loss 计算方式

统一 assistant-only 自回归 SFT，五类监督在同一 causal LM 序列上通过字段边界分别统计：

```
L = L_action + lf*L_feedback + lo*L_observed + lw*L_why + lp*L_plan
```

- `lf = lo = lw = lp = 1.0`（写入 `start` 事件与每个 checkpoint 的 `train_config`）。
- 只有 assistant target token 参与 CE；system prompt、tools schema、user 指令、图像 token、历史工具调用与回执全部 `-100`。
- 每个字段按自身 token 数独立归一化，并单独上报 `loss` 与有效 `tokens`。
- target span 通过 prefix/full 序列对齐精确定位，不使用 `start = L - n_t` 估算；prefix 全部 `-100` 已在 smoke 中逐 token 验证。
- 超长（> 8192）不裁剪 target：Collator 抛错并跳过该 micro-batch，计数写入 `skipped_overlong`（本轮全程 **0**）。

## 7. 完整超参数

| 参数 | 值 |
|---|---|
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| Scheduler | Cosine |
| Warmup | 300 steps |
| Gradient clipping | 1.0 |
| Precision | BF16 |
| Micro batch size | 1 |
| Gradient accumulation | 1（16 卡：16×1×1=16） |
| **Global batch size** | **16** |
| Max sequence length | 8192 |
| Total optimizer steps | 10,000 |
| Save interval | 2,500 |
| Log interval | 20 |
| DataLoader workers | 3 |

### 7.1 并行方式：跨实例 2×8 = 16 卡

两台独立 ModelArts Notebook 各 8 张 910B3，不使用 ModelArts 作业提交：

- **静态 `RANK_TABLE_FILE`**：由 `hccn_tool -i N -ip -g` 读出的 16 个 29.83.x.x 设备 IP 生成（version 1.0 / server_count 2 / device_ip + rank_id），HCCL 通信域由静态表建立，绕开被封锁的主机 RootInfo 建链。
- **SFS 文件版 c10d Store**：仅交换 rank 寻址用的汇合键；**梯度不走 SFS**，仍通过 NPU HCCL 传输。
- **自写 spawner**：每机 8 进程，`RANK = node*8 + local`，`WORLD_SIZE = 16`；`DistributedSampler` 保证各 rank 数据不重叠，只有一个逻辑模型，每个 optimizer step 全局一次更新。

global batch 与 8 卡方案完全等价（16 = 8×1×2 = 16×1×1），只有墙钟时间不同。

## 8. 实际 global optimizer steps 与耗时

| 项目 | 认知增强（16 卡） | V2 原始（8 卡，对照） |
|---|---|---|
| 实际 optimizer steps | **10,000 / 10,000** | 10,000 / 10,000 |
| 总耗时 | **14.98 h** | 26.34 h |
| 速率 | 5.393 s/step | 9.481 s/step |
| 样本呈现 | 10,000 × 16 = 160,000 | 同 |
| epoch 等效 | **4.896** | 4.895 |
| 跳过超长 batch | 0 | 0 |
| 最终 lr | 0.0（余弦末端） | 0.0 |

## 9. Loss 变化（认知增强版）

总 loss：13.1250 → **0.4180**

| step | total | feedback | observed | why | plan | action |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.1250 | 5.2500 | 2.2656 | 2.6250 | 2.5625 | 0.3926 |
| 1000 | 0.7852 | 0.0000 | 0.0100 | 0.0030 | 0.0010 | 0.7730 |
| 2000 | 0.4902 | 0.0000 | 0.0070 | 0.0030 | 0.0050 | 0.4730 |
| 3000 | 0.6016 | 0.0000 | 0.0100 | 0.0060 | 0.0010 | 0.5820 |
| 4000 | 1.0234 | 0.0070 | 0.7380 | 0.0160 | 0.0540 | 0.2100 |
| 5000 | 0.8516 | 0.0010 | 0.6990 | 0.0010 | 0.0890 | 0.0620 |
| 6000 | 0.7031 | 0.0000 | 0.0020 | 0.0010 | 0.0010 | 0.6990 |
| 7000 | 0.4902 | 0.0000 | 0.3770 | 0.0070 | 0.0130 | 0.0920 |
| 8000 | 0.6211 | 0.0000 | 0.0010 | 0.0090 | 0.0010 | 0.6130 |
| 9000 | 0.4551 | 0.0000 | 0.2890 | 0.0010 | 0.0040 | 0.1620 |
| 10000 | 0.4180 | 0.0000 | 0.2300 | 0.0340 | 0.0150 | 0.1400 |

各字段首值 → 末 50 条均值（附末段平均有效 token 数）：

| 字段 | first | last50 | tok_last |
|---|---:|---:|---:|
| feedback | 5.2500 | **0.0000** | 28.1 |
| observed | 2.2656 | **0.1234** | 35.1 |
| why | 2.6250 | **0.0082** | 61.8 |
| plan | 2.5625 | **0.0120** | 67.5 |
| action | 0.3926 | **0.3000** | 94.8 |

**五类监督均有实际 target token（每步约 24–120 token/类，总 target token 236–326），全部实际参与 Loss。** action 收敛得更平缓是因为其 token 数最多、参数空间最大（工具名 + 参数 JSON），属预期。

对比：V2 8 卡仅有单一总 loss（1.8791 → 0.0892），无法区分各认知环节。

## 10. 四个 checkpoint 保存状态

直连 OBS 列举核对（非日志转述）：

| checkpoint | 文件数 | 大小 | `obs_ok` |
|---|---:|---:|---|
| checkpoint-2500 | 8 | 793.2 MB | true |
| checkpoint-5000 | 8 | 793.2 MB | true |
| checkpoint-7500 | 8 | 793.2 MB | true |
| checkpoint-10000 | 8 | 793.2 MB | true |

每个 checkpoint 内含：

```
adapter_model.safetensors   264,320,456 B   （只存 LoRA，不复制 4.5B 基座）
adapter_config.json                 343 B
optimizer.pt                528,896,203 B
scheduler.pt                      1,401 B
rng_state/            （torch.pt）
trainer_state.json          1,321–1,323 B   （含 global_step / samples_seen）
training_config.yaml              902 B
data_manifest.json           148–149 B
```

OBS 根：`obs://<BUCKET>/astra_agent_sft_v2_cog_16gpu/`
本地 run 目录：`work_20261117/astra_agent_sft_v2_cog_16gpu/`（正式模式 `keep-local 0`，SFS 不留副本，staging 在 `/tmp`）

## 11. 中断与恢复记录

- 正式训练从 step 0 连续跑到 10,000，**无中断**。
- 开跑前的 16 卡恢复能力已单独验证：从 `checkpoint-8` 启动 → `start` 事件 `step=8` → 继续执行 9,10,11,12 → 保存 `checkpoint-12` 且 `obs_ok=true` → 8 个本地 rank 退出码 0。说明 optimizer / scheduler / RNG / trainer_state 均可正确接续。
- 调试期（均未影响正式 run）遇到过并已修复：CWD 导致的相对路径被误判为 HF repo；`mp.spawn` 使 DataLoader 需 pickle 含 sqlite 连接的数据集；SFS 上长驻进程追加日志为 0 字节。

## 12. 是否完整完成 10K

**是。** `global_step=10000`，`samples_seen=160,000`，`epoch_equiv=4.896`，lr 按余弦衰减到 0，四个保存点齐全且 OBS 校验通过。

## 13. 修改文件清单 与 V2 不变性核对

### 新增（未改动任何 V2 文件）

| 文件 | 作用 |
|---|---|
| `src/astra_sfs_store.py` | SFS 文件版 c10d Store（仅 CPU 汇合） |
| `src/astra_cog_spawn.py` | 跨实例 spawner：读 NPU IP、生成静态 rank table、每机起 8 进程 |
| `src/astra_cross16_collective_check.py` | 16 rank 集合通信探针（FP32/BF16 all_reduce + broadcast） |
| `src/agent_sft_v2_cog_train.py` | 认知训练入口（**仅**新增 store 分支，见下） |
| `scripts/node_run.sh`、`launch_cog16.sh`、`launch_cog_save.sh`、`launch_cog_resume.sh`、`poll_cog16.sh` | 启动与巡检 |

`src/agent_sft_v2_cog_train.py` 的唯一改动是进程组初始化增加了 `ASTRA_STORE_DIR` 分支：

```python
if store_dir:
    dist.init_process_group(backend="hccl", store=SFSStore(store_dir),
                            rank=rank, world_size=world)
else:
    dist.init_process_group(backend="hccl")   # 原 8 卡路径，行为不变
```

### V2 原有配置核对

| 项目 | 状态 |
|---|---|
| `data/agent_sft_v2_A/*` | 未修改 |
| `src/agent_sft_v2_{dataset,train,view_index}.py` | 未修改 |
| V2 run 目录与 checkpoint | 未修改 |
| 模型 / Tokenizer / chat template | 未修改 |
| LoRA rank/alpha/dropout/target modules | 未修改 |
| lr / wd / warmup / clip / max_len / 10K / save 2500 | 未修改 |
| global batch | 16（不变，仅并行度 8→16） |
| 训练数据与 train/val 划分 | 未修改 |

V2 训练在 notebook-pb-3 上同期完整跑完 10,000 步（step 4,900 时本轮工作正在进行，全程未被触碰，最终 10,000 步、26.34 h、4 个 checkpoint `obs_ok=true`）。

## 14. 尚未做的事

- 未做成功率评测、模型对比、消融。
- 对照评测（V2 checkpoint-10000 vs 认知增强 checkpoint-10000，同环境/同任务/同 episode）为独立阶段，结果另出报告。
