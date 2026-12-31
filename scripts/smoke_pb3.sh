#!/usr/bin/env bash
# 8-card single-node smoke for Astra agent SFT v2 on notebook-pb-3.
# Runs the real trainer for a few optimizer steps so DDP/HCCL, the assistant mask,
# the native tool-call target and the OBS checkpoint path are all exercised.
set -Eeuo pipefail
PROJ=/path/to/workspace/Astra-CogDistill-VLA
RUN=/path/to/workspace/work_20261117/smoke_pb3
mkdir -p "$RUN/logs"
# Direct append redirection, NOT `exec > >(tee ...)`: under setsid/nohup the
# process substitution leaves the script with no usable stdout and the log stays
# 0 bytes with no child process started.
exec >>"$RUN/logs/smoke.log" 2>&1

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HCCL_IF_IP=$(hostname -I | awk '{print $1}')
export HCCL_CONNECT_TIMEOUT=1800
export MA_MOUNT_PATH=/tmp MOX_OBS_CLIENT_LOG=0
set +u; source /usr/local/Ascend/ascend-toolkit/set_env.sh; set -u

PY="$PROJ/.venvA/bin/python"
echo "== smoke on $(hostname) =="
"$PY" -c "import torch,torch_npu,transformers,peft;print('torch',torch.__version__,'npu',torch_npu.__version__,'tf',transformers.__version__)"
# `npu-smi info | head` under `set -o pipefail` reports SIGPIPE as a failure and
# kills the script before training starts; capture then slice instead.
NPS="$(npu-smi info 2>/dev/null || true)"
printf '%s\n' "$NPS" | sed -n '1,10p' || true

cd "$PROJ"
# NOTE the `--` separator: torchrun's own parser owns everything before it and
# `--log` collides with its `--log-dir` (ambiguous option) otherwise. Everything
# after `--` is passed untouched to agent_sft_v2_train.py.
exec "$PY" -m torch.distributed.run \
  --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port=39042 \
  -- src/agent_sft_v2_train.py \
  --data data/agent_sft_v2_A \
  --views-dir data/raw/views \
  --view-index data/agent_sft_v2_A/view_tar_index.sqlite \
  --interface data/raw/interface.json \
  --model models/Qwen3-VL-4B-Instruct \
  --out "$RUN/checkpoints" \
  --log "$RUN/logs/train.jsonl" \
  --obs-uri obs://<BUCKET>/astra_agent_sft_v2_qwen3vl4b_10k \
  --keep-local 1 \
  --smoke-steps "${SMOKE_STEPS:-30}" \
  --total-steps 10000 --save-steps 2500 --log-steps 5 \
  --micro-bs 1 --accum 2 --num-workers 2
