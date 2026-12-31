#!/usr/bin/env bash
P=/path/to/workspace/Astra-CogDistill-VLA
cd "$P" || exit 9
"$P/.venvA/bin/python" src/verify_cog.py > /tmp/verify_cog.out 2>&1
rc=$?
echo "RC=$rc"
tail -40 /tmp/verify_cog.out
exit 0
