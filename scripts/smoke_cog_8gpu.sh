#!/usr/bin/env bash
# 8-card single-node smoke for cognition supervision (task spec: NNODES=1).
#
#   world_size = 8 x micro_bs 1 x accum 2 = global batch 16   (V2 unchanged)
#
# Runs on notebook-a3c4 (8 idle 910B3). Never touches notebook-pb-3 / the V2 run.
# Output goes to astra_agent_sft_v2_cog_8gpu -- never the V2 or 16-card dirs.
set -Eeo pipefail
umask 027

WORK=/home/ma-user/work
[ -d "$WORK/liwenhao" ] || WORK=/mnt/sfs-turbo-wangfei
PROJ=$WORK/liwenhao/<WORKSPACE_ID>/Astra-CogDistill-VLA
RUN=$WORK/liwenhao/<WORKSPACE_ID>/work_20261117/astra_agent_sft_v2_cog_8gpu
LIVE=/tmp/astracog8
mkdir -p "$RUN/logs" "$LIVE"
exec >>"$LIVE/smoke.log" 2>&1

echo "== cog 8-card smoke on $(hostname) $(date -Is) =="
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HCCL_IF_IP=$(hostname -I | awk '{print $1}')
export HCCL_CONNECT_TIMEOUT=1800
export MA_MOUNT_PATH=/tmp MOX_OBS_CLIENT_LOG=0
set +eu
source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
set +u

PY="$PROJ/.venvA/bin/python"
"$PY" -c "import torch,torch_npu,transformers,peft;print('torch',torch.__version__,'npu',torch_npu.__version__,'tf',transformers.__version__)"
NPS="$(npu-smi info 2>/dev/null || true)"; printf '%s\n' "$NPS" | sed -n '1,10p' || true

cd "$PROJ"
# `--` is mandatory: `--log` otherwise collides with torchrun's own --log-dir.
exec "$PY" -m torch.distributed.run \
  --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port=39080 \
  -- src/agent_sft_v2_cog_train.py \
  --data data/agent_sft_v2_A \
  --cog-dir data/agent_sft_v2_A_cog \
  --views-dir data/raw/views \
  --view-index data/agent_sft_v2_A/view_tar_index.sqlite \
  --interface data/raw/interface.json \
  --model models/Qwen3-VL-4B-Instruct \
  --out "$RUN/checkpoints" \
  --log "$LIVE/train.jsonl" \
  --obs-uri obs://<BUCKET>/astra_agent_sft_v2_cog_8gpu \
  --keep-local 1 \
  --micro-bs 1 --accum 2 \
  --total-steps 10000 --save-steps 8 --log-steps 1 \
  --smoke-steps "${SMOKE_STEPS:-8}" \
  --lambda-feedback 1.0 --lambda-observed 1.0 \
  --lambda-why 1.0 --lambda-plan 1.0 \
  --num-workers 2
