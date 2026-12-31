#!/usr/bin/env bash
P=/path/to/workspace/Astra-CogDistill-VLA
cd "$P" || exit 9
"$P/.venvA/bin/python" src/inspect_failed_substeps.py > /tmp/failed_sub.out 2>&1
rc=$?
echo "RC=$rc"
tail -45 /tmp/failed_sub.out
exit 0
