#!/usr/bin/env bash
# Launch the formal 10K run fully detached, logging to LOCAL /tmp disk.
# SFS append semantics proved unreliable for a long-running detached writer
# (0-byte logs), so the live log lives on /tmp and is mirrored to SFS.
set -u
P=/path/to/workspace/Astra-CogDistill-VLA
RUN=/path/to/workspace/work_20261117/astra_agent_sft_v2_qwen3vl4b_10k
LIVE=/tmp/astra10k
mkdir -p "$RUN/logs" "$RUN/checkpoints" "$LIVE"

if pgrep -f "agent_sft_v2_train.py" >/dev/null 2>&1; then
  echo "ALREADY RUNNING:"; pgrep -af "agent_sft_v2_train.py" | head -3; exit 0
fi

cd "$P" || exit 9
nohup setsid bash "$P/scripts/run_10k_pb3.sh" </dev/null >"$LIVE/boot.log" 2>&1 &
PID=$!
disown 2>/dev/null || true
echo "launched pid=$PID  live log: $LIVE/boot.log"
sleep 50
echo "--- alive? ---"
ps -o pid,stat,etime,rss,cmd -p "$PID" 2>/dev/null || echo "pid $PID gone"
echo "--- workers ---"
pgrep -af "agent_sft_v2_train.py" | head -3
echo "--- boot.log (tail 25) ---"
tail -25 "$LIVE/boot.log" 2>/dev/null || echo "(none)"
echo "--- sizes ---"
ls -l "$LIVE/boot.log" "$P/logs/train.jsonl" 2>/dev/null
