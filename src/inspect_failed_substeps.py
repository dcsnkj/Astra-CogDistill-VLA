#!/usr/bin/env python3
"""Inspect failed substeps: what fields exist when ok=false."""
import json
import os

P = "/path/to/workspace/Astra-CogDistill-VLA"
DATA = os.path.join(P, "data/agent_sft_v2_A")

turns = [json.loads(l) for l in open(os.path.join(DATA, "turns.jsonl"),
                                     encoding="utf-8")]
shown = 0
for t in turns:
    te = t.get("tool_execution") or {}
    rr = (te.get("raw_results") or [])
    rec = rr[0].get("receipt") if rr and isinstance(rr[0], dict) else None
    if not rec:
        continue
    subs = rec.get("substeps") or []
    for s in subs:
        if s.get("ok") is False:
            print(json.dumps(s, ensure_ascii=False, indent=1))
            print("--- parent ok:", rec.get("ok"), "stopped:", rec.get("stopped"),
                  "done:", rec.get("done"))
            shown += 1
            if shown >= 3:
                raise SystemExit
print("(none found)" if shown == 0 else f"shown {shown}")
