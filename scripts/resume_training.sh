#!/bin/bash
# Resume both groups to the full 900-step budget with the verified fast-save path.
cd /path/to/workspace/Astra-CogDistill-VLA
mkdir -p checkpoints logs
for d in 0 1 2 3; do
  ASCEND_RT_VISIBLE_DEVICES=$d setsid nohup .venvA/bin/python -u src/train.py \
    --mode action --out checkpoints/qwen35_action_sft/shard_${d} \
    --bs 4 --accum 4 --max-steps 900 --save-steps 100 --log-steps 20 \
    --workers 0 --img-size 336 --max-len 1024 --lr_lora 1e-4 \
    --frame-cache data/frame_cache > logs/action_d${d}.log 2>&1 < /dev/null &
done
for d in 4 5 6 7; do
  ASCEND_RT_VISIBLE_DEVICES=$d setsid nohup .venvA/bin/python -u src/train.py \
    --mode cognitive --out checkpoints/qwen35_astra_cogdistill/shard_${d} \
    --bs 4 --accum 4 --max-steps 900 --save-steps 100 --log-steps 20 \
    --workers 0 --img-size 336 --max-len 1024 --lr_lora 1e-4 \
    --frame-cache data/frame_cache > logs/cognitive_d${d}.log 2>&1 < /dev/null &
done
sleep 8
echo "launched $(pgrep -f 'src/trai[n].py'|wc -l) trainers"
