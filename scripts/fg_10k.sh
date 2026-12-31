#!/usr/bin/env bash
# Definitive foreground test: run the formal script with output to /tmp, letting it
# reach training, then report. If this works, the script is fine and only the
# detachment method is at fault.
set -u
P=/path/to/workspace/Astra-CogDistill-VLA
echo "== remote run_10k_pb3.sh actual content (key lines) =="
grep -n "set -E\|exec \|source /usr\|torch.distributed\|--total-steps" "$P/scripts/run_10k_pb3.sh"

echo "== foreground run for 300s, log to /tmp/fg10k.log =="
cd "$P" || exit 9
timeout 300 bash "$P/scripts/run_10k_pb3.sh" >/tmp/fg10k.log 2>&1
rc=$?
echo "RC=$rc  (124 = still running when timeout hit, which is GOOD)"
echo "== log size: $(stat -c%s /tmp/fg10k.log 2>/dev/null) =="
echo "== first 12 lines =="
sed -n '1,12p' /tmp/fg10k.log
echo "== grep progress =="
grep -E "lora|event|loss|Traceback|Error|error|FATAL" /tmp/fg10k.log | tail -12
exit 0
