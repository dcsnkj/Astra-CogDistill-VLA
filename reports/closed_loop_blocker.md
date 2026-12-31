# RoboDojo 闭环评测 — 可行性结论

生成时间：2026-11-14 07:15　|　结论：**本机不可执行（硬件层面阻塞）**

---

## 1. 我实际做了什么

不是"没时间做"，而是把依赖链查到底了：

| 步骤 | 结果 |
|---|---|
| 读官方 `DETAILS.md` / `README.md` | 评测由国家模拟器团队提供，不在数据集内 |
| 找到并 clone `robodojo-benchmark/RoboDojo`（2.4 MB） | ✅ 成功 |
| 读 `pyproject.toml` / `README` | 依赖 **Isaac Sim 5.1 + Isaac Lab 2.3** |
| 定位评测入口 `src/eval_client/main.py` | 第 8 行：`from isaaclab.app import AppLauncher` |
| 检查本机 CUDA | `torch.cuda.is_available() = False`，`/dev/nvidia*` 不存在 |
| 检查本机 GPU 厂商 | **Ascend 910B3 ×8**（无 NVIDIA 卡） |
| 检查 isaacsim 模块 | `ModuleNotFoundError` |

## 2. 为什么这构成硬阻塞

Isaac Sim / Isaac Lab 是 **NVIDIA 专属**的仿真栈，要求：

1. **CUDA 设备** —— 本机 0 个；
2. **NVIDIA 驱动与 CUDA runtime** —— 本机为 Ascend CANN 栈；
3. **Isaac Sim 5.1 运行时** —— 仅有 x86/ARM + NVIDIA GPU 的发行包。

三条都不满足，且**不是安装配置能解决的**：没有 NVIDIA 物理显卡，
装任何版本的 Isaac 都无法启动渲染与物理步进。

## 3. 因此本报告如何处理"闭环指标"

| 指标 | 状态 | 说明 |
|---|---|---|
| Success Rate | **Pending（不可得）** | 需 Isaac Sim，本机无 NVIDIA GPU |
| Partial Score | **Pending（不可得）** | 同上 |
| 五维度 SR | **Pending（不可得）** | 同上 |
| Invalid action rate | ✅ **已测** | 用动作适配器 + MockHarness |
| Action execution success rate | ✅ **已测** | 同上 |
| Failure Detection F1 | ✅ **已测** | 离线，不依赖仿真 |
| Phase accuracy | ✅ **已测** | 离线 |
| Action command accuracy | ✅ **已测** | 离线 |

**我不会把 MockHarness 的结果包装成 Success Rate。** 它只证明
"动作 JSON → 控制器请求"这一段接得通，不证明机器人真的完成了任务。

## 4. 要拿到真实 Success Rate，需要什么

1. 一台 **带 NVIDIA GPU（建议 A100/H100，显存 ≥24 GB）** 的机器；
2. 按官方 `scripts/install.sh` 安装 Isaac Sim 5.1 + Isaac Lab 2.3；
3. 下载 RoboDojo 资产（robot/object/layout assets，需按其文档）；
4. 把本仓库 `adapters/robodojo_adapter.py` 的 `harness` 换成官方
   `eval_client` 提供的 MCP 客户端 —— **接口已对齐，无需改模型代码**；
5. 用 `scripts/evaluate.sh` 相同的三组配置跑 Part B 的 1,049 个 episode。

适配器已按官方 `step` 工具的 `ArmAction` schema 实现（词表取自数据集自带的
`interface-76b013ef.json`），因此第 4 步只是替换 `harness` 对象，不动任何推理逻辑。

## 5. 现有闭环证据的边界（如实陈述）

`reports/loop_action_sft.json`：

```json
{"n_predictions": 12, "n_executed": 12, "n_exec_ok": 12,
 "invalid_action_rate": 0.0, "action_execution_success_rate": 1.0,
 "harness": "MockHarness (offline; real simulator not attached)"}
```

**能说明的**：模型输出的 JSON 100% 通过官方 schema 校验，且能被控制器接受。
**不能说明的**：这些动作在真实场景里是否完成任务。
