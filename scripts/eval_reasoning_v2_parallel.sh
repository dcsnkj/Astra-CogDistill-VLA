#!/bin/bash
set -euo pipefail
cd /path/to/workspace/Astra-CogDistill-VLA
PY=.venvA/bin/python
run_eval () {
  local device="$1"; local name="$2"; local adapter="$3"; local mode="$4"; local cohort="$5"
  shift 5
  (
    echo "START name=$name device=$device mode=$mode cohort=$cohort $(date -Is)"
    ASCEND_RT_VISIBLE_DEVICES="$device" "$PY" -u src/evaluate.py \
      --adapter "$adapter" --mode "$mode" --n 50 \
      --out "reports/evalB_${name}.json" "$@" \
      > "logs/evalB_${name}.log" 2>&1
    echo "DONE name=$name device=$device $(date -Is)"
  ) > "logs/driver_${name}.log" 2>&1 &
}
run_eval 1 r_old_r2cohort checkpoints/qwen35_astra_reasoning/shard_0/final reasoning reasoning_only --reasoning-only --seed 42
run_eval 2 r_v2_r2cohort checkpoints/qwen35_astra_reasoning_v2/shard_1/final reasoning reasoning_only --reasoning-only --seed 42
run_eval 3 r_v2_legacy50 checkpoints/qwen35_astra_reasoning_v2/shard_1/final reasoning legacy50
wait
echo "PARALLEL_EVALS_DONE $(date -Is)"
