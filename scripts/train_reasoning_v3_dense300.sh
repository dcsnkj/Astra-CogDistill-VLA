#!/bin/bash
set -euo pipefail
cd /path/to/workspace/Astra-CogDistill-VLA
mkdir -p checkpoints/qwen35_astra_reasoning_v3_dense300 logs
ASCEND_RT_VISIBLE_DEVICES=0 setsid nohup .venvA/bin/python -u src/train.py \
  --mode reasoning --reasoning-required \
  --reason-manifest data/manifests/reasoning_v3.jsonl \
  --out checkpoints/qwen35_astra_reasoning_v3_dense300 \
  --bs 4 --accum 4 --epochs 20 --max-steps 300 \
  --save-steps 50 --log-steps 10 \
  --workers 0 --img-size 336 --max-len 1152 --lr_lora 5e-5 \
  --lam-action 1.0 --lam-reason 2.0 --frame-cache data/frame_cache \
  > logs/reasoning_v3_dense300.log 2>&1 < /dev/null &
echo $! > checkpoints/qwen35_astra_reasoning_v3_dense300/pid
echo "launched reasoning_v3_dense300"
