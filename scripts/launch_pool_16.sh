#!/usr/bin/env bash
# 2x8 pool launcher for Astra agent SFT v2 10K (Qwen3-VL-4B, language-tower LoRA).
#
# Storage reality (2026-11-17): the wangfei-sfs-2 turbo file system is UNAVAILABLE
# -- ModelArts rejects job creation with ModelArts.2981 and the notebook mount
# hangs on read/write. So this job mounts ONLY the 30TB SFS read-write and keeps
# checkpoints off SFS entirely: each save is staged in TMPDIR and pushed to OBS.
#
# The platform runs THIS SAME script on every worker; VC_TASK_INDEX is node_rank.
set -Eeo pipefail
umask 027

PROJ=/path/to/workspace/Astra-CogDistill-VLA
RUN_OUT=/path/to/workspace/work_20261117/astra_agent_sft_v2_qwen3vl4b_10k
LOGDIR="$RUN_OUT/logs"
mkdir -p "$LOGDIR"
# Live logs go to container-local /tmp, NOT to SFS: a long-running detached
# appender on this SFS yields a 0-byte file. SFS keeps only a completion copy.
LIVE=/tmp/astra16_${VC_TASK_INDEX:-0}
mkdir -p "$LIVE"
exec >>"$LIVE/worker_${VC_TASK_INDEX:-0}.log" 2>&1
trap 'cp -f "$LIVE/worker_${VC_TASK_INDEX:-0}.log" "$LOGDIR/" 2>/dev/null || true; cp -f "$LIVE/train_${VC_TASK_INDEX:-0}.jsonl" "$LOGDIR/" 2>/dev/null || true' EXIT

export TMPDIR=$(mktemp -d /tmp/astrasft.XXXXXXXX)
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HCCL_IF_IP=$(hostname -I | awk '{print $1}')
export HCCL_CONNECT_TIMEOUT=1800
export MA_MOUNT_PATH=/tmp MOX_OBS_CLIENT_LOG=0
# CANN's set_env.sh is not `set -e` clean (internal helpers return non-zero), so
# source it with errexit/nounset off and ignore its status.
set +eu
source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
set +u

# Pick an interpreter that really has torch+torch_npu+transformers+peft. The SFS
# venv was created on the notebook and links to an anaconda path that exists only
# there; the pool image ships its own PyTorch env, so probe both.
pick_python() {
  local cands=(
    "$PROJ/.venvA/bin/python"
    /home/ma-user/anaconda3/envs/PyTorch-2.7.1/bin/python
    "$(command -v python3 || true)"
  )
  for py in "${cands[@]}"; do
    [ -x "$py" ] || continue
    if "$py" - <<'PY' >/dev/null 2>&1
import torch, torch_npu, transformers, peft
PY
    then echo "$py"; return 0; fi
  done
  return 1
}
PY="$(pick_python)" || { echo "FATAL: no python with torch+torch_npu+transformers+peft"; exit 3; }

echo "== worker ${VC_TASK_INDEX:-0} on $(hostname) =="
echo "python=$PY"
echo "VC_WORKER_HOSTS=${VC_WORKER_HOSTS:-unset} VC_TASK_INDEX=${VC_TASK_INDEX:-unset}"
"$PY" -c "import torch,torch_npu,transformers,peft;print('torch',torch.__version__,'npu',torch_npu.__version__,'tf',transformers.__version__,'peft',peft.__version__)"
# `npu-smi info | head` under `set -o pipefail` turns SIGPIPE into a fatal error
# and kills the worker before torchrun starts; capture then slice instead.
NPS="$(npu-smi info 2>/dev/null || true)"
printf '%s\n' "$NPS" | sed -n '1,14p' || true
timeout 30 df -h /mnt/sfs-turbo-wangfei 2>/dev/null | sed -n '1,2p' || echo "WARN: 30T df timed out"

MASTER_ADDR="${VC_WORKER_HOSTS%%,*}"
MASTER_ADDR="${MASTER_ADDR%%:*}"
NNODES="${ASTRA_NNODES:-2}"
NPROC="${ASTRA_NPROC:-8}"
PORT="${ASTRA_MASTER_PORT:-39041}"
EXTRA="${ASTRA_EXTRA_ARGS:-}"

cd "$PROJ"
# The `--` separator is REQUIRED: torchrun's own parser owns everything before
# it, and `--log` is ambiguous with its --log-dir/--logs-specs options, which
# aborts the job instantly. Everything after `--` goes to the trainer verbatim.
exec "$PY" -m torch.distributed.run \
  --nnodes="$NNODES" --nproc_per_node="$NPROC" \
  --node_rank="${VC_TASK_INDEX:-0}" \
  --master_addr="$MASTER_ADDR" --master_port="$PORT" \
  -- src/agent_sft_v2_train.py \
  --data data/agent_sft_v2_A \
  --views-dir data/raw/views \
  --view-index data/agent_sft_v2_A/view_tar_index.sqlite \
  --interface data/raw/interface.json \
  --model models/Qwen3-VL-4B-Instruct \
  --out "$RUN_OUT/checkpoints" \
  --log "$LIVE/train_${VC_TASK_INDEX:-0}.jsonl" \
  --obs-uri obs://<BUCKET>/astra_agent_sft_v2_qwen3vl4b_10k \
  --keep-local 0 \
  --micro-bs 1 --accum 2 \
  --total-steps 10000 --save-steps 2500 --log-steps 20 \
  --num-workers 3 $EXTRA
