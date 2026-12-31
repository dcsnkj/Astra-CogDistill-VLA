#!/usr/bin/env bash
set -Eeuo pipefail
umask 027

PROJ=/path/to/workspace/Astra-CogDistill-VLA
RUN_ROOT=/path/to/workspace/work_20261117/astra_agent_sft_v2_cog_16gpu
RUN="$RUN_ROOT/formal10k_20261117_01"
PY="$PROJ/.venvA/bin/python"
NODE="${VC_TASK_INDEX:-}"
[[ "$NODE" == "0" || "$NODE" == "1" ]] || { echo "FATAL: unexpected VC_TASK_INDEX=$NODE"; exit 4; }
[[ "${MA_NUM_HOSTS:-}" == "2" && "${MA_NUM_GPUS:-}" == "8" ]] || {
  echo "FATAL: expected MA_NUM_HOSTS=2 MA_NUM_GPUS=8; got ${MA_NUM_HOSTS:-unset}/${MA_NUM_GPUS:-unset}"
  exit 4
}
[[ -x "$PY" ]] || { echo "FATAL: validated Python environment missing: $PY"; exit 5; }
[[ -d "$PROJ/data/agent_sft_v2_A" && -d "$PROJ/data/agent_sft_v2_A_cog" ]] || { echo "FATAL: training data missing"; exit 6; }
[[ -f "$PROJ/data/agent_sft_v2_A_cog/cognition.jsonl" ]] || { echo "FATAL: cognition file missing"; exit 6; }
[[ -f "$PROJ/data/agent_sft_v2_A/view_tar_index.sqlite" ]] || { echo "FATAL: view index missing"; exit 6; }
[[ -d "$PROJ/models/Qwen3-VL-4B-Instruct" ]] || { echo "FATAL: Qwen3-VL-4B model missing"; exit 6; }

# Exactly one worker initializes this run directory; the other waits for it.
if [[ "$NODE" == "0" ]]; then
  [[ ! -e "$RUN" ]] || { echo "FATAL: run directory already exists; refusing to overwrite: $RUN"; exit 40; }
  mkdir -p "$RUN/logs" "$RUN/checkpoints"
  printf 'initialized %s on %s\n' "$(date -Is)" "$(hostname)" > "$RUN/run.init"
else
  for _ in $(seq 1 180); do
    [[ -f "$RUN/run.init" ]] && break
    sleep 1
  done
  [[ -f "$RUN/run.init" ]] || { echo "FATAL: worker0 did not initialize run directory"; exit 41; }
fi

if [[ "$NODE" == "0" ]]; then
  trap 'rc=$?; if (( rc != 0 )); then printf "failed rc=%s at %s\n" "$rc" "$(date -Is)" > "$RUN/preflight.fail"; fi' ERR
fi
LOG="$RUN/logs/worker_$NODE.log"
exec > >(tee -a "$LOG") 2>&1

export TMPDIR="$(mktemp -d /tmp/acogsmoke.XXXXXXXX)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HCCL_CONNECT_TIMEOUT=1800
export MA_MOUNT_PATH=/tmp MOX_OBS_CLIENT_LOG=0
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
set -u

echo "=== ASTRA COG 16GPU SMOKE ==="
echo "run=$RUN node=$NODE host=$(hostname) date=$(date -Is)"
echo "hosts=${VC_WORKER_HOSTS:-unset} MA_NUM_HOSTS=$MA_NUM_HOSTS MA_NUM_GPUS=$MA_NUM_GPUS"
echo "python=$PY TMPDIR=$TMPDIR"
timeout 30 findmnt -T /mnt/sfs_turbo_30T -o SOURCE,TARGET,FSTYPE || true
timeout 15 df -h /mnt/sfs_turbo_30T || echo "WARN: df timed out"

"$PY" - <<'PY'
import sys, torch, torch_npu, transformers, peft
print("python", sys.executable)
print("torch", torch.__version__, "torch_npu", torch_npu.__version__)
print("transformers", transformers.__version__, "peft", peft.__version__)
assert tuple(map(int, transformers.__version__.split(".")[:2])) >= (4, 57)
assert torch.npu.is_available(), "NPU backend unavailable"
assert torch.npu.device_count() == 8, f"expected 8 visible NPUs, got {torch.npu.device_count()}"
print("ENVIRONMENT_PASS visible_npus=8")
PY

MASTER_ADDR="${VC_WORKER_HOSTS%%,*}"
MASTER_ADDR="${MASTER_ADDR%%:*}"
[[ -n "$MASTER_ADDR" ]] || { echo "FATAL: empty master address"; exit 7; }
echo "MASTER_ADDR=$MASTER_ADDR MASTER_PORT=39041 WORLD_SIZE=16"
nps="$(npu-smi info 2>/dev/null || true)"
printf '%s\n' "$nps" | sed -n '1,16p'

# Validate supervision once before either worker starts the distributed job.
if [[ "$NODE" == "0" ]]; then
  cd "$PROJ"
  "$PY" src/verify_cog.py
  "$PY" src/precheck_cog.py
  printf 'pass %s\n' "$(date -Is)" > "$RUN/preflight.pass"
else
  for _ in $(seq 1 240); do
    [[ -f "$RUN/preflight.pass" ]] && break
    [[ -f "$RUN/preflight.fail" ]] && { echo "FATAL: worker0 preflight failed"; exit 8; }
    sleep 1
  done
  [[ -f "$RUN/preflight.pass" ]] || { echo "FATAL: preflight receipt missing"; exit 8; }
fi

cd "$PROJ"
exec "$PY" -m torch.distributed.run \
  --nnodes=2 --nproc_per_node=8 --node_rank="$NODE" \
  --master_addr="$MASTER_ADDR" --master_port=39041 \
  -- src/agent_sft_v2_cog_train.py \
  --data data/agent_sft_v2_A \
  --cog-dir data/agent_sft_v2_A_cog \
  --views-dir data/raw/views \
  --view-index data/agent_sft_v2_A/view_tar_index.sqlite \
  --interface data/raw/interface.json \
  --model models/Qwen3-VL-4B-Instruct \
  --out "$RUN/checkpoints" \
  --log "$RUN/logs/train.jsonl" \
  --obs-uri obs://<BUCKET>/astra_agent_sft_v2_cog_16gpu/formal10k_20261117_01 \
  --keep-local 1 \
  --micro-bs 1 --accum 1 \
  --lr 5e-5 --wd 0.01 --warmup-steps 300 \
  --total-steps 10000 --save-steps 1000 --log-steps 20 \
  --smoke-steps 0 \
  --lambda-feedback 1.0 --lambda-observed 1.0 \
  --lambda-why 1.0 --lambda-plan 1.0 \
  --num-workers 2
