#!/usr/bin/env bash
# Run the cognition annotation builder (READ-ONLY w.r.t. V2 data; writes only
# into data/agent_sft_v2_A_cog/).
P=/path/to/workspace/Astra-CogDistill-VLA
cd "$P" || exit 9
"$P/.venvA/bin/python" src/build_agent_sft_v2_cog.py > /tmp/build_cog.out 2>&1
rc=$?
echo "RC=$rc"
tail -40 /tmp/build_cog.out
exit 0
