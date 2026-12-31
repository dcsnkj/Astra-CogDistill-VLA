#!/usr/bin/env bash
# Prove LoRA weights actually change during training (gradient really flows into
# the adapter) and that a saved adapter reloads. Runs 6 steps, saves at step 3
# and step 6, then compares the two adapters.
set -u
P=/path/to/workspace/Astra-CogDistill-VLA
R=/tmp/loracheck
PY="$P/.venvA/bin/python"
rm -rf "$R"; mkdir -p "$R"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export HCCL_IF_IP=$(hostname -I | awk '{print $1}')
export HCCL_CONNECT_TIMEOUT=1800
set +u; source /usr/local/Ascend/ascend-toolkit/set_env.sh; set -u
cd "$P" || exit 9

echo "== 6 steps, save every 3 =="
timeout 900 "$PY" -m torch.distributed.run \
  --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port=39045 \
  -- src/agent_sft_v2_train.py \
  --out "$R/ck" --log "$R/train.jsonl" \
  --keep-local 1 --total-steps 6 --save-steps 3 --log-steps 1 \
  --micro-bs 1 --accum 2 --num-workers 2 2>&1 | grep -E "event|loss|save" | tail -12

echo "== compare checkpoint-3 vs checkpoint-6 =="
"$PY" - <<'PY'
import glob, os, torch
from safetensors.torch import load_file
a = glob.glob("/tmp/loracheck/ck/checkpoint-3/adapter_model.safetensors")
b = glob.glob("/tmp/loracheck/ck/checkpoint-6/adapter_model.safetensors")
print("ckpt3 exists", bool(a), "ckpt6 exists", bool(b))
if a and b:
    A, B = load_file(a[0]), load_file(b[0])
    keys = sorted(set(A) & set(B))
    diffs = [(k, float((A[k].float()-B[k].float()).abs().max().item())) for k in keys]
    moved = [d for d in diffs if d[1] > 0]
    print("shared tensors", len(keys), "tensors that changed", len(moved))
    print("max weight delta", round(max((d[1] for d in diffs), default=0), 8))
    print("nonzero L2 on sample:", round(float(B[keys[0]].float().norm()), 8))
PY
echo "== ckpt tree =="
find "$R/ck" -maxdepth 2 -type f 2>/dev/null | head -20
