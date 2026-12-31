#!/usr/bin/env python3
"""Inventory action verbs, task goals, and success-check fields for Plan/Why."""
import json
import os
import re
from collections import Counter

P = "/path/to/workspace/Astra-CogDistill-VLA"
DATA = os.path.join(P, "data/agent_sft_v2_A")

eps = {}
for line in open(os.path.join(DATA, "episodes.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    eps[e["episode_id"]] = e

turns = [json.loads(l) for l in open(os.path.join(DATA, "turns.jsonl"),
                                     encoding="utf-8")]

verbs = Counter()
checks = Counter()
tools = Counter()
goal_lens = []
sample_goals = []
for t in turns:
    ao = t.get("assistant_output") or {}
    tcs = ao.get("tool_calls") or []
    if tcs:
        tools[tcs[0].get("name")] += 1
        args = tcs[0].get("arguments") or {}
        for s in (args.get("steps") or []):
            s = str(s)
            for v in ("retreat", "close", "open", "grasp", "place",
                      "transfer", "manipulate", "lift", "push", "plan obs",
                      "obs", "home", "release", "insert", "pour", "align",
                      "press", "hold", "rotate", "drop", "pick"):
                if v in s:
                    verbs[v] += 1
    te = t.get("tool_execution") or {}
    for rr in (te.get("raw_results") or []):
        rec = rr.get("receipt") if isinstance(rr, dict) else None
        if not isinstance(rec, dict):
            continue
        for s in (rec.get("substeps") or []):
            for k in (s.get("check") or {}):
                checks[k] += 1
        for k in (rec.get("check") or {}):
            checks[k] += 1

for t in turns[:4000]:
    e = eps.get(t["episode_id"]) or {}
    g = str(e.get("instruction") or "").strip()
    if g:
        goal_lens.append(len(g))
        if len(sample_goals) < 4 and g not in sample_goals:
            sample_goals.append(g)

print("tools:", dict(tools))
print("\nverbs:", dict(verbs.most_common(20)))
print("\ncheck fields:", dict(checks))
print(f"\ngoal length: n={len(goal_lens)} mean={sum(goal_lens)/max(1,len(goal_lens)):.0f}")
print("\nsample goals:")
for g in sample_goals:
    print("  -", g[:160])
