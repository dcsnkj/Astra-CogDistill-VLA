#!/usr/bin/env bash
# XPolicyLab policy entry: start the Astra policy server and drive RoboDojo.
#
# RoboDojo calls this with 10 positional args from its own eval harness:
#   1 bench_name   2 task_name   3 ckpt_name   4 env_cfg_type   5 action_type
#   6 seed         7 policy_gpu_id  8 env_gpu_id  9 policy_conda_env  10 eval_env_conda_env
#
# We only truly need task_name, env_cfg_type, seed and the two GPU ids; the rest
# is accepted and forwarded so this drops into the official harness unchanged.
set -euo pipefail

bench_name="${1:-robodojo}"
task_name="${2:?task_name required}"
ckpt_name="${3:-astra_reasoning}"
env_cfg_type="${4:?env_cfg_type required}"
action_type="${5:-ee}"
seed="${6:-0}"
policy_gpu_id="${7:-0}"
env_gpu_id="${8:-0}"
policy_conda_env="${9:-}"
eval_env_conda_env="${10:-}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADAPTER="${ASTRA_ADAPTER:-${HERE}/../../checkpoints/astra_reasoning}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-4B-Instruct}"
MODE="${MODE:-reasoning}"
ROBO_ROOT="${ROBO_ROOT:-${HERE}/../../../RoboDojo}"

PORT="${PORT:-$(python -c 'import socket;s=socket.socket();s.bind(("",0));print(s.getsockname()[1]);s.close()')}"
echo "[astra] port=${PORT} task=${task_name} cfg=${env_cfg_type} mode=${MODE}"
echo "[astra] adapter=${ADAPTER} base=${BASE_MODEL}"

# ------------------------------------------------------------------ server side
cat > "${HERE}/_deploy_runtime.yml" <<EOF
policy_name: AstraReasoning
protocol: ws
eval_batch: false
port: ${PORT}
host: 0.0.0.0
mode: ${MODE}
adapter_path: ${ADAPTER}
base_model: ${BASE_MODEL}
device: cuda:${policy_gpu_id}
max_new_tokens: 192
img_size: 336
ws_ping_interval_s: 20.0
ws_ping_timeout_s: 20.0
EOF

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    echo "[astra] stopping server PID=${SERVER_PID}"
    kill "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# XPolicyLab ships the websocket server; run it against our Model class.
XPOL_ROOT="${XPOL_ROOT:?set XPOL_ROOT to your XPolicyLab checkout}"
cd "${XPOL_ROOT}"
python setup_policy_server.py --config "${HERE}/_deploy_runtime.yml" &
SERVER_PID=$!

# wait for the port to accept connections (up to 180 s: model load is slow)
for i in $(seq 1 180); do
  if python - "${PORT}" <<'PY' 2>/dev/null
import socket,sys
s=socket.socket(); s.settimeout(1)
sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1])))==0 else 1)
PY
  then
    echo "[astra] server ready after ${i}s"
    break
  fi
  sleep 1
done

# ------------------------------------------------------------------- client side
cd "${ROBO_ROOT}"
CUDA_VISIBLE_DEVICES="${env_gpu_id}" bash scripts/eval_policy.sh \
  --root_dir "${ROBO_ROOT}" \
  --task_name "${task_name}" \
  --env_cfg_type "${env_cfg_type}" \
  --device_id "${env_gpu_id}" \
  --policy_name AstraReasoning \
  --port "${PORT}" \
  --protocol ws \
  --seed "${seed}" \
  --additional_info "ckpt_name=${ckpt_name},action_type=${action_type}"
