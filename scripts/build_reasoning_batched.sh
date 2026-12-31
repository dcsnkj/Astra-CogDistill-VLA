#!/bin/bash
# Build the reasoning dataset in trace batches, appending to one shard per batch.
# The remote supervisor kills long-lived processes, so each batch is short-lived
# and its output is durable before the next batch starts.
cd /path/to/workspace/Astra-CogDistill-VLA
OUT=data/manifests/_reasoning_parts
mkdir -p "$OUT"
rm -f "$OUT"/*.jsonl
mapfile -t FILES < <(ls data/raw/traces/*.jsonl.gz | sort)
N=${#FILES[@]}
BATCH=300
i=0; b=0
while [ $i -lt $N ]; do
  CHUNK=()
  for ((k=0; k<BATCH && i+k<N; k++)); do CHUNK+=("${FILES[$((i+k))]}"); done
  .venvA/bin/python -u src/build_reasoning.py \
      --shard "${CHUNK[@]}" --out "$OUT/part_$(printf %03d $b).jsonl" \
      >> logs/build_reasoning.log 2>&1
  echo "batch $b done ($((i+BATCH))/$N)" >> logs/build_reasoning.log
  i=$((i+BATCH)); b=$((b+1))
done
cat "$OUT"/*.jsonl > data/manifests/reasoning.jsonl 2>/dev/null
echo "MERGED $(wc -l < data/manifests/reasoning.jsonl)" >> logs/build_reasoning.log
