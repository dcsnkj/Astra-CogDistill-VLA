#!/bin/bash
# Offline evaluation of the zero-shot base and both trained models on held-out Part B.
cd /path/to/workspace/Astra-CogDistill-VLA
A=$(ls -d checkpoints/qwen35_action_sft/shard_0/final 2>/dev/null || ls -d checkpoints/qwen35_action_sft/shard_0/ckpt-* 2>/dev/null | sort -V | tail -1)
B=$(ls -d checkpoints/qwen35_astra_cogdistill/shard_4/final 2>/dev/null || ls -d checkpoints/qwen35_astra_cogdistill/shard_4/ckpt-* 2>/dev/null | sort -V | tail -1)
echo "action adapter : $A"
echo "cognitive adapter: $B"
ASCEND_RT_VISIBLE_DEVICES=6 .venvA/bin/python -u src/evaluate.py --adapter none \
  --mode action --n 150 --out reports/eval_zeroshot.json
ASCEND_RT_VISIBLE_DEVICES=6 .venvA/bin/python -u src/evaluate.py --adapter "$A" \
  --mode action --n 150 --out reports/eval_action_sft.json
ASCEND_RT_VISIBLE_DEVICES=7 .venvA/bin/python -u src/evaluate.py --adapter "$B" \
  --mode cognitive --n 150 --out reports/eval_cogdistill.json
.venvA/bin/python -u src/compare.py
