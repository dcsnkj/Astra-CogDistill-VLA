#!/bin/bash
cd /path/to/workspace/Astra-CogDistill-VLA/data/raw
B="https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo/resolve/main"
mkdir -p traces videos
# 1) traces (2106 small files)
python3 - <<'PY' > traces_todo.txt
import json
d=json.load(open('siblings.json'))
for s in d['siblings']:
    n=s['rfilename']
    if n.startswith('traces/'): print(n)
PY
wc -l traces_todo.txt
while read -r f; do
  out="${f}"
  [ -s "$out" ] && continue
  curl -sL --max-time 60 --retry 2 -o "$out" "$B/$f"
done < traces_todo.txt
echo "TRACES_DONE $(ls traces | wc -l) $(date +%T)"

# 2) videos (6300 files) - fetch in parallel
python3 - <<'PY' > videos_todo.txt
import json
d=json.load(open('siblings.json'))
for s in d['siblings']:
    n=s['rfilename']
    if n.startswith('videos/') and n.endswith('.mp4'): print(n)
PY
wc -l videos_todo.txt
cat videos_todo.txt | xargs -P 12 -I{} sh -c 'test -s "{}" || curl -sL --max-time 180 --retry 2 -o "{}" "'"$B"'/{}"'
echo "VIDEOS_DONE $(find videos -name '*.mp4' | wc -l) $(date +%T)"
du -sh traces videos
