#!/bin/bash
set -euo pipefail
cd /path/to/workspace/Astra-CogDistill-VLA
PY=.venvA/bin/python
COMMON=(--mode reasoning --reasoning-only --seed 42 --n 50 --reason-manifest data/manifests/reasoning_v3.jsonl)
ASCEND_RT_VISIBLE_DEVICES=0 "$PY" -u src/evaluate.py \
  --adapter checkpoints/qwen35_astra_reasoning_v2/shard_1/final \
  "${COMMON[@]}" --out reports/evalB_r_v2_on_v3cohort.json \
  > logs/evalB_r_v2_on_v3cohort.log 2>&1
ASCEND_RT_VISIBLE_DEVICES=0 "$PY" -u src/evaluate.py \
  --adapter checkpoints/qwen35_astra_reasoning_v3_dense300/final \
  "${COMMON[@]}" --out reports/evalB_r_v3_dense300_reasoning50.json \
  > logs/evalB_r_v3_dense300_reasoning50.log 2>&1
