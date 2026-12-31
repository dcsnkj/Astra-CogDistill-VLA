#!/usr/bin/env bash
P=/path/to/workspace/Astra-CogDistill-VLA
[ -d "$P" ] || P=/home/ma-user/work/liwenhao/<WORKSPACE_ID>/Astra-CogDistill-VLA
cd "$P" || exit 9
"$P/.venvA/bin/python" src/diag_cog_defects.py > /tmp/diag_cog.out 2>&1
rc=$?
echo "RC=$rc"
grep -vE "UserWarning|warnings.warn" /tmp/diag_cog.out | tail -50
exit 0
