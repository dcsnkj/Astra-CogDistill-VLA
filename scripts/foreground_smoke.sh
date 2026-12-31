#!/usr/bin/env bash
# Foreground diagnostic: run the smoke script and print its real exit code.
P=/path/to/workspace/Astra-CogDistill-VLA
cd "$P" || exit 9
echo "== cwd=$(pwd)"
echo "== id=$(id -u)"
echo "== running smoke_pb3.sh =="
bash "$P/scripts/smoke_pb3.sh"
rc=$?
echo "== RC=$rc"
ls -l /path/to/workspace/work_20261117/smoke_pb3/logs/ 2>/dev/null
echo "== last 20 lines of smoke.log =="
tail -20 /path/to/workspace/work_20261117/smoke_pb3/logs/smoke.log 2>/dev/null || echo "(no log)"
exit 0
