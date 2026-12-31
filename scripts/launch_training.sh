#!/bin/bash
# One trainer per NPU (8 total). Extra dataloader workers were removed because
# 8 processes x 2 workers oversubscribed the CPU and starved the accelerators.
cd /path/to/workspace/Astra-CogDistill-VLA
mkdir -p checkpoints logs
run_group () {
  MODE=$1; OUT=$2; DEVS=$3
  for d in $DEVS; do
    ASCEND_RT_VISIBLE_DEVICES=$d setsid nohup .venvA/bin/python -u src/train.py \
      --mode $MODE --out ${OUT}/shard_${d} \
      --bs 4 --accum 4 --max-steps 900 --save-steps 100 --log-steps 20 \
      --workers 0 --img-size 336 --max-len 1024 --lr_lora 1e-4 \
      --frame-cache data/frame_cache \
      > logs/${MODE}_d${d}.log 2>&1 < /dev/null &
  done
}
run_group action    checkpoints/qwen35_action_sft        "0 1 2 3"
run_group cognitive checkpoints/qwen35_astra_cogdistill  "4 5 6 7"
sleep 8
echo "launched $(pgrep -f 'src/trai[n].py' | wc -l) trainers"
