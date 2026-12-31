#!/usr/bin/env bash
P=/path/to/workspace/Astra-CogDistill-VLA
[ -d "$P" ] || P=/home/ma-user/work/liwenhao/<WORKSPACE_ID>/Astra-CogDistill-VLA
cd "$P" || exit 9
"$P/.venvA/bin/python" src/probe_visible_state.py > /tmp/probe_vis.out 2>&1
rc=$?
echo "RC=$rc"
grep -vE "UserWarning|warnings.warn" /tmp/probe_vis.out | head -80
exit 0
