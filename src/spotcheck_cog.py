#!/usr/bin/env python3
"""Stratified spot-check of cognition annotations (task §8.2).

Picks 10 samples from each of ten required categories and writes a reviewable
markdown with: previous receipt truth, Feedback, Observed, Why, Plan, and the
current native Action — so a human can judge correctness turn by turn.
"""
import json
import os
import re

P = "/home/ma-user/work/liwenhao/<WORKSPACE_ID>/Astra-CogDistill-VLA"
if not os.path.isdir(P):
    P = "/path/to/workspace/Astra-CogDistill-VLA"
DATA = os.path.join(P, "data/agent_sft_v2_A")
COG = os.path.join(P, "data/agent_sft_v2_A_cog")
OUT = os.path.join(P, "reports", "COG_SPOTCHECK_100.md")
PER = 10

turns = {}
by_ep = {}
for line in open(os.path.join(DATA, "turns.jsonl"), encoding="utf-8"):
    t = json.loads(line)
    turns[(t["episode_id"], t.get("turn_id"))] = t
    by_ep.setdefault(t["episode_id"], []).append(t)
for e in by_ep:
    by_ep[e].sort(key=lambda x: x.get("turn_id") or 0)

cog = [json.loads(l) for l in open(os.path.join(COG, "cognition.jsonl"),
                                   encoding="utf-8")]


def receipt_truth(turn):
    if not turn:
        return "no previous turn"
    te = turn.get("tool_execution") or {}
    rr = te.get("raw_results") or []
    rec = rr[0].get("receipt") if rr and isinstance(rr[0], dict) else None
    if not isinstance(rec, dict):
        return "no parsed receipt"
    subs = rec.get("substeps") or []
    bad = [s.get("action_id") for s in subs if s.get("ok") is False]
    return (f"ok={rec.get('ok')} done={rec.get('done')} "
            f"stopped={rec.get('stopped')} failed_steps={bad[:3]}")


def action_desc(turn):
    tcs = ((turn.get("assistant_output") or {}).get("tool_calls") or [])
    if not tcs:
        return "(no tool call)"
    tc = tcs[0]
    args = tc.get("arguments") or {}
    steps = args.get("steps") or []
    s = "; ".join(str(x)[:70] for x in steps[:2])
    return f"`{tc.get('name')}` steps={len(steps)} :: {s}"


cats = {k: [] for k in
        ("first", "after_success", "after_failure", "after_partial", "replan",
         "obs_rich", "obs_unknown", "complex", "multi_call", "was_contra")}

for c in cog:
    key = (c["episode_id"], c["turn_id"])
    cur = turns.get(key)
    if cur is None:
        continue
    prev = turns.get((c["episode_id"], c["turn_id"] - 1))
    fb = c["blocks"]["feedback"]
    ob = c["blocks"]["observed"]
    st = fb.get("status")

    if c["turn_id"] == 0 and len(cats["first"]) < PER:
        cats["first"].append(c)
    if st == "success" and len(cats["after_success"]) < PER:
        cats["after_success"].append(c)
    if st in ("failed", "stopped") and len(cats["after_failure"]) < PER:
        cats["after_failure"].append(c)
    if st == "partial" and len(cats["after_partial"]) < PER:
        cats["after_partial"].append(c)
    if st in ("failed", "stopped", "partial") and "adjust" in \
            c["blocks"]["why"]["text"] and len(cats["replan"]) < PER:
        cats["replan"].append(c)
    if ob.get("sub_source") in ("measure_points", "arm_state") and \
            len(cats["obs_rich"]) < PER:
        cats["obs_rich"].append(c)
    if ob.get("source") == "none" and len(cats["obs_unknown"]) < PER:
        cats["obs_unknown"].append(c)
    nsteps = len(((cur.get("assistant_output") or {})
                  .get("tool_calls") or [{}])[0].get("arguments", {})
                 .get("steps") or [])
    if nsteps >= 5 and len(cats["complex"]) < PER:
        cats["complex"].append(c)
    if c.get("n_tool_calls", 0) > 1 and len(cats["multi_call"]) < PER:
        cats["multi_call"].append(c)
    # samples that were contradictory in v2-cognition-1
    if st in ("failed", "stopped", "partial") and \
            len(cats["was_contra"]) < PER:
        cats["was_contra"].append(c)

lines = ["# Cognition spot-check (100 turns, 10 categories x 10)", "",
         "For each turn: the PREVIOUS receipt truth, then the four cognition",
         "blocks, then the current native action.", ""]

for name, items in cats.items():
    lines.append(f"\n## {name}  ({len(items)} samples)\n")
    for c in items[:PER]:
        key = (c["episode_id"], c["turn_id"])
        cur = turns.get(key)
        prev = turns.get((c["episode_id"], c["turn_id"] - 1))
        lines.append(f"### {c['episode_id']} turn {c['turn_id']}")
        lines.append(f"- prev receipt: `{receipt_truth(prev)}`")
        for k in ("feedback", "observed", "why", "plan"):
            b = c["blocks"][k]
            src = b.get("sub_source") or b.get("source")
            lines.append(f"- **{k}** [{src}]: {b['text'][:400]}")
        lines.append(f"- action: {action_desc(cur)}")
        lines.append("")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8").write("\n".join(lines))
print("wrote", OUT)
print("category sizes:", {k: len(v) for k, v in cats.items()})
print("total samples:", sum(len(v) for v in cats.values()))
