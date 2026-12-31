#!/usr/bin/env bash
# Tiny launcher: start the smoke detached and prove the child really started.
set -u
P=/path/to/workspace/Astra-CogDistill-VLA
R=/path/to/workspace/work_20261117/smoke_pb3
mkdir -p "$R/logs"

pkill -f "agent_sft_v2_train.py" 2>/dev/null || true
sleep 1
: >"$R/logs/smoke.log"
cd "$P" || exit 9

setsid bash "$P/scripts/smoke_pb3.sh" </dev/null >"$R/boot.log" 2>&1 &
PID=$!
echo "launched pid=$PID"
sleep 20
echo "--- child still alive? ---"
ps -o pid,ppid,stat,etime,cmd -p "$PID" 2>/dev/null || echo "pid $PID gone"
echo "--- pgrep ---"
pgrep -af "smoke_pb3|agent_sft_v2_train|torch.distributed" | grep -v pgrep | head -6
echo "--- smoke.log size: $(stat -c%s "$R/logs/smoke.log" 2>/dev/null) ---"
sed -n '1,25p' "$R/logs/smoke.log" 2>/dev/null
echo "--- boot.log size: $(stat -c%s "$R/boot.log" 2>/dev/null) ---"
sed -n '1,25p' "$R/boot.log" 2>/dev/null
