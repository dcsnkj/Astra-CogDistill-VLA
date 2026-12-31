#!/usr/bin/env python3
"""Reproduce the reported cognition defects and inventory real evidence sources.

Diagnostics (read-only):
  1. count Feedback/Why contradictions (feedback says failure/stopped but why says
     "succeeded")
  2. count Observed UNKNOWN and check whether those turns DO have usable
     robot-state / image / measure evidence that the generator ignored
  3. show Plan samples that are mere action restatements
  4. inventory the receipt fields that carry real state (obs.arms.tcp, gripper,
     gap_mm, joints, labels, budget)
"""
import json
import os
import re
from collections import Counter

P = "/path/to/workspace/Astra-CogDistill-VLA"
DATA = os.path.join(P, "data/agent_sft_v2_A")
COG = os.path.join(P, "data/agent_sft_v2_A_cog")

turns = {}
for line in open(os.path.join(DATA, "turns.jsonl"), encoding="utf-8"):
    t = json.loads(line)
    turns[(t["episode_id"], t.get("turn_id"))] = t

cog = [json.loads(l) for l in open(os.path.join(COG, "cognition.jsonl"),
                                   encoding="utf-8")]
print(f"cog records: {len(cog)}  turns: {len(turns)}")

# ---- 1. Feedback/Why contradiction -----------------------------------------
FAIL_WORDS = re.compile(r"\b(FAILURE|failed|stopped early|ok=false|"
                        r"did not reach|unavailable|unknown)\b", re.I)
SUCC_WORDS = re.compile(r"\bsucceeded\b", re.I)

contra = []
for c in cog:
    fb = c["blocks"]["feedback"]["text"]
    wh = c["blocks"]["why"]["text"]
    fb_bad = bool(FAIL_WORDS.search(fb))
    wh_ok = bool(SUCC_WORDS.search(wh))
    if fb_bad and wh_ok:
        contra.append((c["episode_id"], c["turn_id"], fb[:150], wh[:150]))
print(f"\n[1] Feedback(bad) + Why(succeeded) contradictions: {len(contra)}")
for x in contra[:3]:
    print("   ", x[0], "turn", x[1])
    print("      FB:", x[2])
    print("      WHY:", x[3])

# ---- 2. Observed UNKNOWN vs actually available evidence --------------------
unk_total = 0
unk_with_state = 0
unk_with_images = 0
unk_with_measure = 0
obs_src = Counter()
for c in cog:
    ob = c["blocks"]["observed"]
    obs_src[ob["source"]] += 1
    if ob["source"] != "none":
        continue
    unk_total += 1
    key = (c["episode_id"], c["turn_id"])
    t = turns.get(key)
    if not t:
        continue
    # (a) previous receipt carries real robot state (available at decision time)
    prev = turns.get((c["episode_id"], c["turn_id"] - 1))
    if prev:
        rr = ((prev.get("tool_execution") or {}).get("raw_results") or [])
        rec = rr[0].get("receipt") if rr and isinstance(rr[0], dict) else None
        if rec and isinstance(rec.get("obs"), dict):
            arms = (rec.get("obs") or {}).get("arms") or {}
            if any((arms.get(s) or {}).get("tcp") for s in ("left", "right")):
                unk_with_state += 1
        # measure labels in previous receipt
        if rec and rec.get("labels"):
            unk_with_measure += 1
    # (b) current turn has images
    imgs = (t.get("observation") or {}).get("images") or []
    if imgs:
        unk_with_images += 1

print(f"\n[2] Observed source counts: {dict(obs_src)}")
print(f"    UNKNOWN turns: {unk_total}")
print(f"      ... with previous-receipt robot state (tcp): {unk_with_state}")
print(f"      ... with current-turn images:               {unk_with_images}")
print(f"      ... with measure labels in prev receipt:    {unk_with_measure}")

# ---- 3. Plan = action restatement? ----------------------------------------
plan_restate = 0
for c in cog:
    pl = c["blocks"]["plan"]["text"]
    if pl.startswith("Plan: call `"):
        plan_restate += 1
print(f"\n[3] Plan that only restates the tool call: {plan_restate} "
      f"({100*plan_restate/len(cog):.1f}%)")

# ---- 4. what state fields actually exist ----------------------------------
keys = Counter()
sample_obs = None
for t in turns.values():
    rr = ((t.get("tool_execution") or {}).get("raw_results") or [])
    rec = rr[0].get("receipt") if rr and isinstance(rr[0], dict) else None
    if not (rec and isinstance(rec.get("obs"), dict)):
        continue
    o = rec["obs"]
    for k in o:
        keys[k] += 1
    if sample_obs is None and o.get("arms"):
        sample_obs = o
print(f"\n[4] receipt.obs field counts: {dict(keys)}")
if sample_obs:
    print("    sample obs:", json.dumps(sample_obs, ensure_ascii=False)[:600])
