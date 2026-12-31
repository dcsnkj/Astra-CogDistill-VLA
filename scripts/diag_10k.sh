#!/usr/bin/env bash
# Diagnose why run_10k_pb3.sh exits immediately: run it in foreground with xtrace.
set -u
P=/path/to/workspace/Astra-CogDistill-VLA
RUN=/path/to/workspace/work_20261117/astra_agent_sft_v2_qwen3vl4b_10k
echo "== dir perms =="
ls -ld "$RUN" "$RUN/logs" "$RUN/checkpoints" 2>&1
echo "== can we write? =="
( echo test > "$RUN/logs/_wtest" && echo "WRITE OK" && rm -f "$RUN/logs/_wtest" ) 2>&1
echo "== xtrace of run script (first 60 lines of trace) =="
timeout 120 bash -x "$P/scripts/run_10k_pb3.sh" 2>&1 | sed -n '1,60p'
echo "== RC=$? =="
