#!/bin/bash
set -euo pipefail
cd /path/to/workspace/Astra-CogDistill-VLA
ASCEND_RT_VISIBLE_DEVICES=0 .venvA/bin/python -u src/evaluate.py \
  --adapter checkpoints/qwen35_astra_reasoning_v3_dense300/final \
  --mode reasoning --reasoning-only --seed 42 --n 50 \
  --reason-manifest data/manifests/reasoning_v3.jsonl \
  --out reports/evalB_r_v3_dense300_reasoning50.json \
  > logs/evalB_r_v3_dense300_reasoning50.log 2>&1
