#!/bin/bash
cd /path/to/workspace/Astra-CogDistill-VLA/data/raw
B="https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo/resolve/main"
mkdir -p videos
python3 - <<'PY' > vid_todo.txt
import json
d=json.load(open('siblings.json'))
for s in d['siblings']:
    n=s['rfilename']
    if n.startswith('videos/') and n.endswith('.mp4'): print(n)
PY
wc -l < vid_todo.txt
cat vid_todo.txt | xargs -P 16 -I{} sh -c 'test -s "{}" || curl -sL --max-time 240 --retry 2 -o "{}" "'"$B"'/{}"'
echo "VIDEOS_DONE $(find videos -name '*.mp4'|wc -l) $(date +%T)"
du -sh videos
