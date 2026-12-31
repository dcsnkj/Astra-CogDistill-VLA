#!/bin/bash
# Model A — Action-only SFT, 4 NPUs (0-3).
# Equivalent to `--mode action` in src/train.py; see configs/action_sft.yaml.
cd /path/to/workspace/Astra-CogDistill-VLA
mkdir -p checkpoints logs
for d in ${DEVICES:-0 1 2 3}; do
  ASCEND_RT_VISIBLE_DEVICES=$d setsid nohup .venvA/bin/python -u src/train.py \
    --mode action --out checkpoints/qwen35_action_sft/shard_${d} \
    --bs 4 --accum 4 --max-steps ${MAX_STEPS:-900} --save-steps 100 --log-steps 20 \
    --workers 0 --img-size 336 --max-len 1024 --lr_lora ${LR:-1e-4} \
    --frame-cache data/frame_cache > logs/action_d${d}.log 2>&1 < /dev/null &
  echo "  launched shard_${d} on NPU ${d}"
done
sleep 6
echo "trainers running: $(pgrep -f 'src/trai[n].py' | wc -l)"
