#!/bin/bash
set -euo pipefail
cd /path/to/workspace/Astra-CogDistill-VLA
PY=.venvA/bin/python
run_eval () {
  local name="$1"
  local adapter="$2"
  local mode="$3"
  local cohort="$4"
  shift 4
  echo "START name=$name mode=$mode cohort=$cohort adapter=$adapter $(date -Is)"
  ASCEND_RT_VISIBLE_DEVICES=0 "$PY" -u src/evaluate.py \
    --adapter "$adapter" --mode "$mode" --n 50 \
    --out "reports/evalB_${name}.json" "$@" \
    > "logs/evalB_${name}.log" 2>&1
  echo "DONE name=$name $(date -Is)"
}
# Same 50 Part-B causal-message samples for all four model variants.
run_eval action_r2cohort checkpoints/qwen35_action_sft/shard_0/final action reasoning_only --reasoning-only --seed 42
run_eval cog_r2cohort checkpoints/qwen35_astra_cogdistill/shard_4/final cognitive reasoning_only --reasoning-only --seed 42
run_eval r_old_r2cohort checkpoints/qwen35_astra_reasoning/shard_0/final reasoning reasoning_only --reasoning-only --seed 42
run_eval r_v2_r2cohort checkpoints/qwen35_astra_reasoning_v2/shard_1/final reasoning reasoning_only --reasoning-only --seed 42
# Historical 50-step sample, to compare directly with the previous clean R evaluation.
run_eval r_v2_legacy50 checkpoints/qwen35_astra_reasoning_v2/shard_1/final reasoning legacy50
echo "ALL_EVALS_DONE $(date -Is)"
