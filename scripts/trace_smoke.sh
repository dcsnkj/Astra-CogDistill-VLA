#!/usr/bin/env bash
# Line-by-line trace of the smoke script head to find the exact fatal statement.
set -u
P=/path/to/workspace/Astra-CogDistill-VLA
R=/path/to/workspace/work_20261117/smoke_pb3
mkdir -p "$R/logs"

echo "STEP1 mktemp"
export TMPDIR=$(mktemp -d /tmp/astrasft.XXXXXXXX) && echo "  TMPDIR=$TMPDIR" || echo "  mktemp FAILED"

echo "STEP2 env exports"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "  ok"

echo "STEP3 hostname -I"
HI=$(hostname -I) && echo "  hostname -I => '$HI'" || echo "  hostname -I FAILED"

echo "STEP4 HCCL_IF_IP"
export HCCL_IF_IP=$(hostname -I | awk '{print $1}')
echo "  HCCL_IF_IP='$HCCL_IF_IP'"

echo "STEP5 set_env"
set +u; source /usr/local/Ascend/ascend-toolkit/set_env.sh; set -u
echo "  rc=$?"

echo "STEP6 python check"
PY="$P/.venvA/bin/python"
"$PY" -c "import torch,torch_npu,transformers,peft;print('  torch',torch.__version__)" 2>/dev/null
echo "  py rc=$?"

echo "STEP7 npu-smi capture"
NPS="$(npu-smi info 2>/dev/null || true)"
printf '%s\n' "$NPS" | sed -n '1,3p'
echo "  nps rc=$?"

echo "STEP8 exec into train"
cd "$P" || exit 9
exec "$PY" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port=39043 \
  src/agent_sft_v2_train.py --smoke-steps 2 --total-steps 10000 --log "$R/logs/trace_train.jsonl" \
  --out "$R/checkpoints_trace" --keep-local 1 --micro-bs 1 --accum 2 --num-workers 0 --log-steps 1
