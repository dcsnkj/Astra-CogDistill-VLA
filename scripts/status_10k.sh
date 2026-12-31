#!/usr/bin/env bash
# Status report for the formal 10K run.
P=/path/to/workspace/Astra-CogDistill-VLA
RUN=/path/to/workspace/work_20261117/astra_agent_sft_v2_qwen3vl4b_10k
LIVE=/tmp/astra10k

echo "===== ALIVE ====="
ps -o pid,stat,etime,rss,cmd -p "$(pgrep -f 'torch.distributed.run' | head -1)" 2>/dev/null | head -3 || echo "MAIN GONE"
echo "worker count: $(pgrep -cf 'agent_sft_v2_train.py')"

echo "===== PROGRESS (train.jsonl) ====="
if [ -f "$RUN/logs/train.jsonl" ]; then
  wc -l <"$RUN/logs/train.jsonl" | xargs echo "lines:"
  grep -E '"event": "step"' "$RUN/logs/train.jsonl" | tail -3
  echo "-- saves --"
  grep -E '"event": "save"' "$RUN/logs/train.jsonl" | tail -5 || echo "(no checkpoint yet)"
else
  echo "(train.jsonl not created yet)"
fi

echo "===== LIVE LOG TAIL ====="
tail -12 "$LIVE/boot.log" 2>/dev/null

echo "===== NPU ====="
npu-smi info 2>/dev/null | grep -E "^\| [0-7] +910B3" || true

echo "===== DISK ====="
df -h /mnt/sfs-turbo-wangfei 2>/dev/null | tail -1
