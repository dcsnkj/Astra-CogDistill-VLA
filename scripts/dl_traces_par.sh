#!/bin/bash
cd /path/to/workspace/Astra-CogDistill-VLA/data/raw
B="https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo/resolve/main"
cat traces_todo.txt | xargs -P 24 -I{} sh -c 'test -s "{}" || curl -sL --max-time 60 --retry 3 -o "{}" "'"$B"'/{}"'
echo "TRACES_DONE $(ls traces | wc -l) $(date +%T)"
