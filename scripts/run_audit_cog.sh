#!/usr/bin/env bash
# Run the evidence audit on the remote box and show the last 60 lines.
P=/path/to/workspace/Astra-CogDistill-VLA
cd "$P" || exit 9
"$P/.venvA/bin/python" src/audit_cog_evidence.py > /tmp/audit_cog.out 2>&1
rc=$?
echo "RC=$rc"
tail -60 /tmp/audit_cog.out
exit 0
