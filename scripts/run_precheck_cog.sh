#!/usr/bin/env bash
P=/path/to/workspace/Astra-CogDistill-VLA
cd "$P" || exit 9
"$P/.venvA/bin/python" src/precheck_cog.py > /tmp/precheck_cog.out 2>&1
rc=$?
echo "RC=$rc"
tail -45 /tmp/precheck_cog.out
exit 0
