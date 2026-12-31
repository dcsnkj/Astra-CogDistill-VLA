# 闭环 Success Rate：怎么跑、结果怎么读、以及为什么必须谨慎

> **先说结论（请务必看清）**
>
> 1. 下面这套接入代码是**按 RoboDojo 官方 WebSocket 协议真实写出来的**，不是伪代码。
> 2. 但它**从未在真实 Isaac Sim 里跑通过** —— 我们原机器是 Ascend 910B3，没有 NVIDIA GPU，
>    装不了 Isaac Sim（NVIDIA 专属栈）。
> 3. 所以 **success rate 目前是 Pending，不是 0，也不是任何已知数字。**
>    我不会用 MockHarness 的结果冒充 success rate。

---

## 1. 闭环链路是什么

```
┌─────────────────────┐   ws://host:port    ┌──────────────────────┐
│  RoboDojo           │  msgpack frames     │  XPolicyLab          │
│  eval_client/main.py│ ──────────────────► │  setup_policy_server │
│  (Isaac Sim + PhysX)│ ◄────────────────── │  → our Model class   │
└─────────────────────┘   action dict       └──────────────────────┘
        ▲                                              │
        │ get_obs: vision[<cam>].color (HWC uint8)     │ 我们的 Qwen3-VL adapter
        │          state[<arm>_ee_pose], instruction   │
```

- **RoboDojo 只提供模拟器一侧**（`eval-only` 发布）。
- **policy server 一侧归 XPolicyLab**，而 RoboDojo 仓库里 `XPolicyLab/` 是**空目录**。
  我们已 clone 官方 XPolicyLab 并按其 `client_server/ws/protocol` 实现。

---

## 2. 一次性跑通步骤

### 2.1 装 Isaac Sim 与 RoboDojo

```bash
git clone https://github.com/robodojo-benchmark/RoboDojo.git
cd RoboDojo
# 官方安装（Isaac Sim 5.1 + Isaac Lab 2.3）
bash scripts/install.sh
# 下载机器人 / 物体 / 场景资产
bash scripts/init_assets.sh
```

显存提示：官方建议 ≥ 24 GB。**4090 24 GB 是下限**，`num_envs` 建议先用 1。

### 2.2 装 XPolicyLab

```bash
git clone https://github.com/XPolicyLab/XPolicyLab.git
cd XPolicyLab
pip install -e .          # 提供 client_server.ws.model_server
```

### 2.3 放好我们的策略目录

```bash
cp -r <本包>/closed_loop/astra_policy  XPolicyLab/policy/AstraReasoning
# 目录内容：model.py / deploy.yml / eval.sh / adapter_loader.py / dataset.py
```

`XPolicyLab/policy/AstraReasoning/model.py` 里 `Model` 类必须能被
`setup_policy_server.py` 以 `XPolicyLab.policy.<policy_name>.model` 导入，
所以目录名 **AstraReasoning** 和 `deploy.yml` 里的 `policy_name` 必须一致。

### 2.4 指向我们的 checkpoint

```bash
export ASTRA_ADAPTER=/abs/path/checkpoints/astra_reasoning
export BASE_MODEL=Qwen/Qwen3-VL-4B-Instruct
export MODE=reasoning          # reasoning | cognitive | action
export XPOL_ROOT=/abs/path/XPolicyLab
export ROBO_ROOT=/abs/path/RoboDojo
```

### 2.5 先做**单任务小样本**冒烟（强烈建议）

```bash
cd $XPOL_ROOT
bash policy/AstraReasoning/eval.sh \
  robodojo <TASK_NAME> astra_reasoning arx_x5 ee 0 0 0 "" 
```

先只跑 1 个 task、1 个 episode，确认：
- policy server 起来了（日志有 `[astra] server ready`）
- RoboDojo 能连上（日志无 `connection refused`）
- `validate_action_dict` 不报 `Unexpected state keys` / `dim mismatch`

> **这三条任一失败，说明接入还没通，不要开始全量评测。**

### 2.6 全量 Part B

Part B 是 1,044 episodes。用 RoboDojo 自带的批量脚本按 task 分组跑：

```bash
cd $ROBO_ROOT
# 参考 scripts/robodojo.sh 的用法，逐 task 提交；不要一次起满 42 个 task
bash scripts/robodojo.sh <your_task_list>
```

跑完汇总：

```bash
# RoboDojo 输出在 eval_result/ 下，自带 summarize
python src/eval_client/summarize.py  # 若版本内无此脚本，用下面的自写汇总
```

---

## 3. 动作桥接：这里是最大的风险点

我们的模型输出**离散工具调用**：

```json
{"phase":"contact","failure_detected":false,"observed":"...","why":"...",
 "plan":"...","command":"move_delta","arm":"B","args":{"dpos":[0,0,0.09]},
 "intent":"retreat"}
```

RoboDojo 的 `validate_action_dict` 要的是**每臂 7 维绝对位姿**：

```python
{"left_ee_pose": np.array(7),        # xyz + quat(wxyz)
 "right_ee_pose": np.array(7),
 "left_ee_joint_state": np.array(1),  # 夹爪
 "right_ee_joint_state": np.array(1)}
```

`astra_policy/model.py` 里的 `_apply()` 做的是**状态积分**：

| 模型输出 | 桥接动作 |
|---|---|
| `move_delta.dpos` | 累加到该臂 `ee_pose` 的 xyz |
| `move_ee.position`（带 `at`） | 视为相对量累加 |
| `move_ee.position`（不带 `at`） | 视为绝对量覆盖 |
| `move_ee.rotation` | 覆盖四元数 |
| `gripper.action=close/open` | 夹爪 0.0 / 1.0 |
| `gripper.width_mm` | 归一化到 0–1 |
| `home` | 归零位姿 + 张开 |
| `hold` / `move_joints` | 保持上一帧位姿（不让环境跳变） |

**必须知道的后果：**

- 这套映射是**我们写的**，模型从来没学过"输出 ee_pose"。
- 数据集里的 `move_ee.position` 常常是相对于某个**测量点**（`at` 字段），
  而我们拿不到那个测量点 → 只能当相对量近似。
- 所以 **sim 的 success rate 会显著低于离线 command 准确率**，
  这不是 bug，是表示层不匹配。真要提升，得把动作空间改成连续位姿后重训。

如果你想先验证"链路通不通"而不被这个问题干扰，可以先跑
`allow_dummy_policy` 式的固定动作基线（见 `model.py` 注释），
确认 sim→server→action 三段都通，再换真模型。

---

## 4. 结果怎么读

RoboDojo 会在 `eval_result/<run_id>/` 下产出：

```
eval_result/<run_id>/
├── <task>_<case>/result.json     # 每 case 的 success / score
└── summary.json                  # 汇总
```

关键字段：

| 字段 | 含义 |
|---|---|
| `success_rate` | 成功 episode / 总 episode（**这才是任务成功率**） |
| `score` | 官方部分分（非 0/1 的连续分） |
| `eval_time` | 实际评测 episode 数 |

按五个维度（Generalization / Memory / Precision / Long-Horizon / Open）
分别汇总，就得到报告需要的"五维度 SR"。

---

## 5. 交付时请如实转述的边界

1. **离线指标（json_valid / cmd_acc / phase_acc / failure F1）已验证**，
   在 Ascend 910B3 上跑出，Part B，n=50。
2. **success rate 未验证**，因为原机器无 NVIDIA GPU。
3. 我们**没有**用 MockHarness 的数字冒充 success rate。
4. 动作桥接是工程近似，sim 指标与 offline 指标不可直接比较。
5. 不要报"机器人任务成功率"除非你真的在 Isaac Sim 里跑完了 1,044 episodes。

---

## 6. 常见失败

| 现象 | 原因 |
|---|---|
| `ModuleNotFoundError: client_server` | XPolicyLab 没 `pip install -e .` |
| `connection refused ws://localhost:<port>` | server 还没起完就发了请求；加大 §2.5 的等待 |
| `Unexpected state keys: ['_raw_output']` | 我的 `get_action` 多带了调试键；删掉 `_raw_output`/`_parsed` 再返回 |
| `dim mismatch: expected 7, got ...` | 位姿没补到 7 维（xyz+quat） |
| `Multiple action types found` | 同时给了 `*_joint_state` 和 `*_ee_pose`；只留 `ee_pose` |
| Isaac Sim 起不来 | 驱动版本 / CUDA 版本不匹配；先跑官方 `smoke_docker.sh` |
| OOM | `num_envs` 调 1，或降分辨率 |
