#!/usr/bin/env python3
"""Debug ungrounded Observed numbers: show the claim vs the source window."""
import json
import os
import re

P = "/path/to/workspace/Astra-CogDistill-VLA"
if not os.path.isdir(P):
    P = "/home/ma-user/work/liwenhao/<WORKSPACE_ID>/Astra-CogDistill-VLA"
DATA = os.path.join(P, "data/agent_sft_v2_A")
COG = os.path.join(P, "data/agent_sft_v2_A_cog")
VIS = 400

turns = {}
for line in open(os.path.join(DATA, "turns.jsonl"), encoding="utf-8"):
    t = json.loads(line)
    turns[(t["episode_id"], t.get("turn_id"))] = t

cog = [json.loads(l) for l in open(os.path.join(COG, "cognition.jsonl"),
                                   encoding="utf-8")]


def visible(turn):
    te = (turn or {}).get("tool_execution") or {}
    rr = te.get("raw_results") or []
    if not rr or not isinstance(rr[0], dict):
        return ""
    tx = rr[0].get("result_texts") or []
    return (tx[0] if tx else "")[:VIS]


shown = 0
for c in cog:
    ob = c["blocks"]["observed"]
    src = ob.get("sub_source")
    if src not in ("measure_points", "arm_state", "substep_arms"):
        continue
    m = re.search(r"turn_(\d+)\.", ob.get("evidence_ref", ""))
    if not m:
        continue
    ref = int(m.group(1))
    win = visible(turns.get((c["episode_id"], ref)))
    win_nums = [float(x) for x in re.findall(r"-?\d+\.\d+", win)]
    miss = []
    for tok in re.findall(r"-?\d+\.\d{2,3}", ob["text"]):
        v = float(tok)
        if not any(abs(v - w) <= 5e-4 for w in win_nums):
            miss.append(tok)
    if not miss:
        continue
    print("=" * 78)
    print(f"{c['episode_id']} turn {c['turn_id']}  source={src} ref_turn={ref}")
    print("CLAIM :", ob["text"][:320])
    print("MISSING:", miss[:6])
    print("WINDOW:", win[:380].replace("\n", " "))
    shown += 1
    if shown >= 3:
        break
