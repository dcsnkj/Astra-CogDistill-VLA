#!/usr/bin/env bash
# Run the trainer directly in the foreground with output to /tmp (local disk),
# so SFS append semantics cannot hide the real error.
set -u
P=/path/to/workspace/Astra-CogDistill-VLA
R=/tmp/smokerun
mkdir -p "$R"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HCCL_IF_IP=$(hostname -I | awk '{print $1}')
export HCCL_CONNECT_TIMEOUT=1800
export MA_MOUNT_PATH=/tmp MOX_OBS_CLIENT_LOG=0
set +u; source /usr/local/Ascend/ascend-toolkit/set_env.sh; set -u
PY="$P/.venvA/bin/python"
cd "$P" || exit 9

echo "== direct torchrun, no wrapper, log to /tmp =="
"$PY" -m torch.distributed.run \
  --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port=39044 \
  -- src/agent_sft_v2_train.py \
  --data data/agent_sft_v2_A \
  --views-dir data/raw/views \
  --view-index data/agent_sft_v2_A/view_tar_index.sqlite \
  --interface data/raw/interface.json \
  --model models/Qwen3-VL-4B-Instruct \
  --out "$R/checkpoints" \
  --log "$R/train.jsonl" \
  --keep-local 1 --smoke-steps 4 --total-steps 10000 \
  --save-steps 2500 --log-steps 1 \
  --micro-bs 1 --accum 2 --num-workers 2
rc=$?
echo "== TRAIN_RC=$rc"
echo "== train.jsonl =="
tail -15 "$R/train.jsonl" 2>/dev/null || echo "(none)"
exit 0
