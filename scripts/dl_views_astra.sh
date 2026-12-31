#!/bin/bash
# Download views/ WebDataset shards (images the teacher actually received).
# Resume-safe: skip files that already exist with nonzero size.
cd /path/to/workspace/Astra-CogDistill-VLA/data/raw
B="https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo/resolve/main"
mkdir -p views
ls views/views-s0-*.tar 2>/dev/null | wc -l > views_have.txt
# enumerate the shard list from the repo tree (siblings.json already local)
python3 - <<'PY' > views_todo.txt
import json
d=json.load(open('siblings.json'))
for s in d['siblings']:
    n=s['rfilename']
    if n.startswith('views/') and n.endswith('.tar'):
        print(n)
PY
# also fetch metadata.csv if missing
test -s views/metadata.csv || curl -sL --max-time 120 --retry 3 -o views/metadata.csv "$B/views/metadata.csv"
wc -l views_todo.txt
cat views_todo.txt | xargs -P 6 -I{} sh -c 'test -s "{}" || curl -sL --max-time 1800 --retry 3 -o "{}" "'"$B"'/{}"'
echo "VIEWS_DONE $(ls views/views-s0-*.tar 2>/dev/null | wc -l) tars $(du -sh views | cut -f1) $(date +%T)"
