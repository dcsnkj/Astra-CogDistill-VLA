#!/usr/bin/env bash
# One-shot offline evaluation for all three experiments on Part B.
#
#   bash run_offline_eval.sh                      # n=50 per experiment (fast)
#   N=300 bash run_offline_eval.sh                # larger, slower
#   BASE_MODEL=/path/to/Qwen3-VL-4B-Instruct bash run_offline_eval.sh
#
# Produces reports/<mode>.json + reports/<mode>_preds.json and prints a
# side-by-side comparison table at the end.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
cd "${ROOT}"

N="${N:-50}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-4B-Instruct}"
DEVICE="${DEVICE:-0}"
mkdir -p reports

export ASCEND_RT_VISIBLE_DEVICES="${DEVICE}"   # ignored on CUDA
export CUDA_VISIBLE_DEVICES="${DEVICE}"

echo "=============================================================="
echo " Astra-CogDistill-VLA  |  offline eval on Part B (held-out)"
echo " n=${N} per experiment  base=${BASE_MODEL}  device=${DEVICE}"
echo "=============================================================="

run_one () {
  local mode="$1" adapter="$2"
  if [[ ! -d "${adapter}" ]]; then
    echo "[SKIP] ${mode}: adapter dir missing -> ${adapter}"
    return 0
  fi
  echo ""
  echo ">>> ${mode}  (${adapter})"
  python -u src/evaluate.py \
    --adapter "${adapter}" \
    --base "${BASE_MODEL}" \
    --mode "${mode}" \
    --n "${N}" \
    --out "reports/${mode}.json" \
    2>&1 | grep -v -E "UserWarning|warnings\.warn|generation flags" || true
}

run_one reasoning  checkpoints/astra_reasoning
run_one cognitive  checkpoints/astra_cognitive
run_one action     checkpoints/astra_action

echo ""
echo "=============================================================="
echo " SUMMARY"
echo "=============================================================="
python - <<'PY'
import json, os
rows = []
for mode in ("action", "cognitive", "reasoning"):
    p = f"reports/{mode}.json"
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    if d.get("partial"):
        print(f"[warn] {mode}: only partial ({d.get('n')} samples) — rerun to finish")
    fd = d.get("failure_detection", {})
    rows.append((mode, d.get("n"), d.get("json_valid_rate"),
                 d.get("action_command_acc"), d.get("phase_acc"), fd.get("f1")))
hdr = ("experiment", "n", "json_valid", "cmd_acc", "phase_acc", "failure_F1")
print("{:<12}{:>6}{:>12}{:>10}{:>12}{:>12}".format(*hdr))
for r in rows:
    print("{:<12}{:>6}{:>12}{:>10}{:>12}{:>12}".format(
        r[0], r[1], r[2], r[3], r[4], r[5]))
print("\nNOTE: these are OFFLINE step-level metrics on 5 stratified dimensions.")
print("      They are NOT robot task success rate. See README section 6.")
PY

echo ""
echo "[done] per-experiment JSON: reports/<mode>.json"
echo "[done] per-sample preds  : reports/<mode>_preds.json"
