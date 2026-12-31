#!/usr/bin/env bash
# DEPRECATED / BLOCKED.
#
# The task specification forbids using a 2-node 16-card pool job as the formal
# entry for this run: training must be 8 cards with
#   NNODES=1, NPROC_PER_NODE=8, WORLD_SIZE=8, micro_bs=1, accum=2  -> global batch 16
#
# Use instead:
#   scripts/smoke_cog_8gpu.sh        (same script; drop --smoke-steps for the
#                                     formal run, --save-steps 2500, keep-local 0)
echo "BLOCKED: launch_cog_pool_16.sh is the deprecated 16-card entry." >&2
echo "Use scripts/smoke_cog_8gpu.sh (8 cards, global batch 16)." >&2
exit 78
