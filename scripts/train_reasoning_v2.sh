#!/bin/bash
set -euo pipefail
cd /path/to/workspace/Astra-CogDistill-VLA
mkdir -p checkpoints logs
# NPU 0 is intentionally avoided because another training job is using it.
for d in ${DEVICES:-1 2 3 4}; do
  ASCEND_RT_VISIBLE_DEVICES=$d setsid nohup .venvA/bin/python -u src/train.py \
    --mode reasoning --out checkpoints/qwen35_astra_reasoning_v2/shard_${d} \
    --bs 4 --accum 4 --max-steps ${MAX_STEPS:-900} --save-steps 100 --log-steps 20 \
    --workers 0 --img-size 336 --max-len 1152 --lr_lora 1e-4 \
    --lam-reason 0.5 --frame-cache data/frame_cache \
    > logs/reasoning_v2_d$d.log 2>&1 < /dev/null &
  echo "launched reasoning_v2 shard_$d on NPU $d"
done
sleep 5
echo "reasoning_v2 trainers launched"
