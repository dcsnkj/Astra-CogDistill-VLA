#!/usr/bin/env bash
# Astra agent SFT v2 — 10K optimizer steps on notebook-pb-3 (1 node x 8 NPU).
# Storage: only the long-lived 30T SFS (439d055b) is used; checkpoints go to OBS
# with local staging in TMPDIR, so no decommissioned sfs-1/2/3 mount is touched.
#
# NOTE: no `set -u` anywhere in this script. Ascend's set_env.sh reads variables
# that are legitimately unset; with `set -u` the `source` aborts the whole worker
# before torchrun ever starts (this was the cause of 0-byte logs and silent exits).
set -Eeo pipefail
umask 027
PROJ=/path/to/workspace/Astra-CogDistill-VLA
RUN=/path/to/workspace/work_20261117/astra_agent_sft_v2_qwen3vl4b_10k
LOGDIR="$RUN/logs"
mkdir -p "$LOGDIR" "$RUN/checkpoints"
# IMPORTANT: no `exec > file` redirection here. Under this SFS the append exec
# silently yields a 0-byte log and the script exits before torchrun starts.
# The detached launcher already redirects stdout/stderr to boot.log.

export TMPDIR=$(mktemp -d /tmp/astrasft.XXXXXXXX)
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HCCL_IF_IP=$(hostname -I | awk '{print $1}')
export HCCL_CONNECT_TIMEOUT=1800
export MA_MOUNT_PATH=/tmp MOX_OBS_CLIENT_LOG=0
# CANN's set_env.sh is not `set -e` clean: it runs helper commands that return
# non-zero internally, which under `set -e` aborts the whole worker right here
# (symptom: 0-byte log, no torchrun, instant exit). Source it with errexit
# disabled and ignore its status -- it only mutates PATH/LD_LIBRARY_PATH.
set +eu
source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
set +u

PY="$PROJ/.venvA/bin/python"
echo "================ FORMAL RUN $(date -Is) on $(hostname) ================"
echo "TMPDIR=$TMPDIR HCCL_IF_IP=$HCCL_IF_IP"
"$PY" -c "import torch,torch_npu,transformers,peft;print('torch',torch.__version__,'npu',torch_npu.__version__,'tf',transformers.__version__,'peft',peft.__version__)"
NPS="$(npu-smi info 2>/dev/null || true)"; printf '%s\n' "$NPS" | sed -n '1,8p' || true
df -h /mnt/sfs-turbo-wangfei 2>/dev/null | sed -n '1,2p' || true

cd "$PROJ"
# `--` is mandatory: `--log` collides with torchrun's own --log-dir and aborts.
exec "$PY" -m torch.distributed.run \
  --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port=39046 \
  -- src/agent_sft_v2_train.py \
  --data data/agent_sft_v2_A \
  --views-dir data/raw/views \
  --view-index data/agent_sft_v2_A/view_tar_index.sqlite \
  --interface data/raw/interface.json \
  --model models/Qwen3-VL-4B-Instruct \
  --out "$RUN/checkpoints" \
  --log "$LOGDIR/train.jsonl" \
  --obs-uri obs://<BUCKET>/astra_agent_sft_v2_qwen3vl4b_10k \
  --keep-local 0 \
  --micro-bs 1 --accum 2 \
  --total-steps 10000 --save-steps 2500 --log-steps 20 \
  --num-workers 3
