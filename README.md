<div align="center">

# Astra-CogDistill-VLA

### Distilling Structured Cognitive Reasoning and Failure Recovery into Vision-Language-Action Models

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-BF16%20%7C%20LoRA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hardware](https://img.shields.io/badge/Accelerator-Ascend%20910B3%20%7C%20CUDA-1F4E79)](#quick-start)
[![License](https://img.shields.io/badge/License-MIT-1B9E77.svg)](LICENSE)

</div>

---

## Overview

**Astra-CogDistill-VLA** investigates whether distilling structured cognitive traces (`phase`, `failure_detected`, `failure_type`, `correction`) alongside action supervision improves Vision-Language-Action (VLA) policies built on **Qwen3-VL-4B-Instruct** under strictly controlled A/B budgets (identical backbone, LoRA rank `r=32, alpha=64`, Part A training split, and optimization schedule).

- **Evidence-Grounded Cognitive Supervision**: Every cognitive slot is derived strictly from tool execution feedback (`ok=false` / `stopped`) rather than final episode outcome, preventing hindsight leakage.
- **Controlled A/B Protocol**: `Model A` (Action-only SFT) vs. `Model B` (Cognitive + Action Distillation, `action_weight=1.0`, `cognitive_weight=1.7`) evaluated on a zero-leakage **Clean Part B** held-out pool (`21,305` turns, `0` Part A overlap).
- **Standalone Evaluation Bundle**: Includes `eval_pkg/` for reproducible offline structured slot evaluation and RoboDojo / Isaac Sim closed-loop benchmarking.

---

## Main Results

<div align="center">
  <img src="assets/fig_results_overview.png" width="96%" alt="Astra-CogDistill-VLA Main Results" />
</div>

### Clean Part B Held-Out Evaluation (`n = 50`, 5-Dimension Stratified)

| Method | JSON Valid | Command Acc | Phase Acc | Failure Prec. | Failure Rec. | Failure F1 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Zero-shot (`Qwen3-VL-4B`) | 10.0% | 2.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Model A: Action SFT | 96.0% | 60.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| **Model B: CogDistill (Ours)** | **100.0%** (`+4.0%`) | **70.0%** (`+10.0%`) | **58.0%** (Emergent) | **93.0%** | **76.0%** | **84.0%** (Emergent) |

### Per-Dimension Command Accuracy (Model A vs. Model B)

| Dimension | Model A (Action SFT) | Model B (CogDistill) | Δ (B − A) |
|---|:---:|:---:|:---:|
| **Open** | 60.0% | **90.0%** | **+30.0%** |
| **Generalization** | 60.0% | **80.0%** | **+20.0%** |
| **Memory** | 40.0% | **50.0%** | **+10.0%** |
| Long-Horizon | 70.0% | 70.0% | 0.0% |
| Precision | 70.0% | 60.0% | −10.0% |

> **Scope Note**: The table above reports offline step-level metrics on the zero-leakage Part B cohort (`reports/OFFLINE_RESULTS_CLEAN.md`). See `reports/REASONING_V3_DENSE300_RESULTS.md` for dense triplet reasoning diagnostics and `reports/AGENT_SFT_V2_COG_10K_TRAINING_REPORT.md` for 16-NPU 10K-step Agent SFT v2 scaling logs.

---

## Repository Structure

```text
Astra-CogDistill-VLA/
├── assets/                  # Publication figures (300 DPI PNG & SVG)
├── configs/                 # Controlled A/B & 10k SFT YAML configs
│   ├── action_sft.yaml
│   ├── cognitive_distill.yaml
│   └── agent_sft_v2_10k.yaml
├── src/                     # Data pipeline, audits, LoRA trainers & NPU collectives
├── src_r3/                  # Reasoning v3 dense supervision pipeline
├── scripts/                 # Training, auditing, and evaluation launch scripts
├── eval_pkg/                # Standalone GPU offline & RoboDojo closed-loop eval bundle
├── reports/                 # Clean evaluation reports and training logs
└── docs/                    # Architecture specs, data splits, and RoboDojo field guide
```

---

## Quick Start

### Installation

```bash
pip install -r requirements.txt
# For Huawei Ascend 910B3 training, install torch_npu matching your CANN toolkit version.
```

### Training & Evaluation

1. Update dataset and backbone paths in `configs/action_sft.yaml` and `configs/cognitive_distill.yaml`.
2. Launch controlled A/B training using the scripts in `scripts/` (or `src/train.py` / `src/agent_sft_v2_cog_train.py`).
3. Run clean Part B offline evaluation:

```bash
python -u src/evaluate.py --adapter checkpoints/qwen35_astra_cogdistill/final --mode cognitive --n 50 --out reports/evalB_cog.json
```

For standalone NVIDIA GPU / Isaac Sim closed-loop evaluation, see [`eval_pkg/README.md`](eval_pkg/README.md).

---

## Citation

```bibtex
@misc{astra_cogdistill_vla_2026,
  title  = {Astra-CogDistill-VLA: Distilling Structured Cognitive Reasoning into Vision-Language-Action Models},
  author = {dcsnkj},
  year   = {2026},
  url    = {https://github.com/dcsnkj/Astra-CogDistill-VLA}
}
```

## License

Released under the [MIT License](LICENSE).
