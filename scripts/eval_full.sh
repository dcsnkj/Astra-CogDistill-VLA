#!/bin/bash
# Full offline evaluation: three models x (action metrics + cognitive metrics),
# broken down by all five official categories.
cd /path/to/workspace/Astra-CogDistill-VLA
export ASCEND_RT_VISIBLE_DEVICES=0
A=checkpoints/qwen35_action_sft/shard_1/ckpt-500
B=checkpoints/qwen35_astra_cogdistill/shard_4/ckpt-500
.venvA/bin/python -u src/evaluate.py --adapter none --mode action --n 120 --out reports/eval_zeroshot.json
.venvA/bin/python -u src/evaluate.py --adapter $A --mode action --n 120 --out reports/eval_action_sft.json
.venvA/bin/python -u src/evaluate.py --adapter $B --mode cognitive --n 120 --out reports/eval_cogdistill.json
.venvA/bin/python -u src/compare.py
