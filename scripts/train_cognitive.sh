#!/bin/bash
# Model B — Astra Cognitive + Action Distillation, 4 NPUs (4-7).
# Identical to train_action_sft.sh except --mode cognitive; see
# configs/cognitive_distill.yaml for why nothing else may change.
cd /path/to/workspace/Astra-CogDistill-VLA
mkdir -p checkpoints logs
for d in ${DEVICES:-4 5 6 7}; do
  ASCEND_RT_VISIBLE_DEVICES=$d setsid nohup .venvA/bin/python -u src/train.py \
    --mode cognitive --out checkpoints/qwen35_astra_cogdistill/shard_${d} \
    --bs 4 --accum 4 --max-steps ${MAX_STEPS:-900} --save-steps 100 --log-steps 20 \
    --workers 0 --img-size 336 --max-len 1024 --lr_lora ${LR:-1e-4} \
    --frame-cache data/frame_cache > logs/cognitive_d${d}.log 2>&1 < /dev/null &
  echo "  launched shard_${d} on NPU ${d}"
done
sleep 6
echo "trainers running: $(pgrep -f 'src/trai[n].py' | wc -l)"
