#!/bin/bash
cd /path/to/workspace/Astra-CogDistill-VLA
export ASCEND_RT_VISIBLE_DEVICES=0
.venvA/bin/python -u src/evaluate.py --adapter checkpoints/qwen35_astra_cogdistill/shard_4/ckpt-500 --mode cognitive --n 50 --out reports/eval_cogdistill.json
