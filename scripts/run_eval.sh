#!/bin/bash
cd /path/to/workspace/Astra-CogDistill-VLA
export ASCEND_RT_VISIBLE_DEVICES=0
A=checkpoints/qwen35_action_sft/shard_1/ckpt-300
B=checkpoints/qwen35_astra_cogdistill/shard_4/ckpt-300
echo "=== zeroshot ==="; .venvA/bin/python -u src/evaluate.py --adapter none --mode action --n 40 --out reports/eval_zeroshot.json
echo "=== action_sft ==="; .venvA/bin/python -u src/evaluate.py --adapter $A --mode action --n 40 --out reports/eval_action_sft.json
echo "=== cogdistill ==="; .venvA/bin/python -u src/evaluate.py --adapter $B --mode cognitive --n 40 --out reports/eval_cogdistill.json
echo "=== compare ==="; .venvA/bin/python -u src/compare.py
