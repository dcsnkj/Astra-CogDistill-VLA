#!/usr/bin/env python3
"""What does the model ACTUALLY see in history? Determines honest Observed text.

V2's dataset digests each tool result as {"status", "result": first 400 chars}.
So any Observed claim must be derivable from: teacher evidence, the visible
part of that digest, or the current images. This probe prints real digests for
`run`, `measure`, and other tools so we know what is legitimately observable.
"""
import json
import os

P = "/path/to/workspace/Astra-CogDistill-VLA"
DATA = os.path.join(P, "data/agent_sft_v2_A")

turns = [json.loads(l) for l in open(os.path.join(DATA, "turns.jsonl"),
                                     encoding="utf-8")]

seen = {}
for t in turns:
    ao = t.get("assistant_output") or {}
    tcs = ao.get("tool_calls") or []
    te = t.get("tool_execution") or {}
    rr = (te.get("raw_results") or [])
    if not tcs or not rr:
        continue
    name = tcs[0].get("name")
    if name in seen:
        continue
    rec = rr[0].get("receipt") if isinstance(rr[0], dict) else None
    texts = rr[0].get("result_texts") or []
    head = texts[0] if texts else ""
    digest = head[:400] + ("…" if len(head) > 400 else "")
    seen[name] = {
        "episode": t["episode_id"],
        "turn": t.get("turn_id"),
        "raw_len": len(head),
        "digest": digest,
        "receipt_keys": sorted(rec.keys()) if isinstance(rec, dict) else None,
        "labels": (rec or {}).get("labels") if isinstance(rec, dict) else None,
        "obs_arms": ((rec or {}).get("obs") or {}).get("arms")
        if isinstance(rec, dict) else None,
    }
    if len(seen) >= 7:
        break

for name, d in seen.items():
    print("=" * 78)
    print(f"TOOL: {name}   ({d['episode']} turn {d['turn']})  raw_len={d['raw_len']}")
    print("VISIBLE DIGEST (what the model sees, 400 chars):")
    print("  " + d["digest"].replace("\n", " ")[:420])
    print("RECEIPT KEYS:", d["receipt_keys"])
    print("LABELS:", json.dumps(d["labels"], ensure_ascii=False)[:200])
    if d["obs_arms"]:
        a = d["obs_arms"]
        print("OBS.ARMS:", json.dumps(a, ensure_ascii=False)[:300])
    print()

# how many receipts are short enough that obs IS visible within 400 chars?
short = 0
total = 0
for t in turns:
    te = t.get("tool_execution") or {}
    rr = (te.get("raw_results") or [])
    if not rr or not isinstance(rr[0], dict):
        continue
    total += 1
    texts = rr[0].get("result_texts") or []
    head = texts[0] if texts else ""
    if "observation_id" in head[:400] or "steps_left" in head[:400]:
        short += 1
print(f"receipts whose obs is visible within first 400 chars: {short}/{total}"
      f" ({100*short/max(1,total):.1f}%)")
