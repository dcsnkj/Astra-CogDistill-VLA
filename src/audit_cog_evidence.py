#!/usr/bin/env python3
"""Audit evidence availability for four cognition supervision fields.

Reads data/agent_sft_v2_A/{episodes,turns}.jsonl and reports, per turn:
  - assistant_output.text present (teacher public message)
  - arguments.evidence present (teacher's own observation/why)
  - tool_execution.receipt.parse_ok and fields (for NEXT turn's feedback)
  - previous-turn receipt availability (feedback evidence)
  - observation images resolvable
"""
import json
import os
import sys
from collections import Counter

P = "/path/to/workspace/Astra-CogDistill-VLA"
DATA = os.path.join(P, "data/agent_sft_v2_A")

ep_split = {}
for line in open(os.path.join(DATA, "episodes.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    ep_split[e["episode_id"]] = e.get("split_role")

turns = [json.loads(l) for l in open(os.path.join(DATA, "turns.jsonl"),
                                     encoding="utf-8")]
print(f"total turns: {len(turns)}")

# group per episode
by_ep = {}
for t in turns:
    by_ep.setdefault(t["episode_id"], []).append(t)
for k in by_ep:
    by_ep[k].sort(key=lambda t: t.get("turn_id") or 0)

stats = Counter()
prev_receipt_ok = Counter()
teacher_text_samples = []
evidence_samples = []
receipt_fields = Counter()
receipt_field_examples = {}

for eid, ts in by_ep.items():
    prev_rec = None
    for t in ts:
        ao = t.get("assistant_output") or {}
        txt = ao.get("text")
        tc = (ao.get("tool_calls") or [])
        te = t.get("tool_execution") or {}
        rr = (te.get("raw_results") or [])
        rec = rr[0].get("receipt") if rr and isinstance(rr[0], dict) else None

        # feedback evidence: previous turn had a parsed receipt
        stats["has_prev_receipt" if prev_rec else "no_prev_receipt(first)"] += 1
        prev_receipt_ok["prev_receipt_parse_ok"] += 1 if prev_rec else 0

        # observed/why evidence
        if txt:
            stats["teacher_text"] += 1
            if len(teacher_text_samples) < 5:
                teacher_text_samples.append((eid, t.get("turn_id"), txt[:400]))
        else:
            stats["no_teacher_text"] += 1
        ev = None
        if tc:
            ev = (tc[0].get("arguments") or {}).get("evidence")
        if ev:
            stats["has_evidence"] += 1
            if len(evidence_samples) < 5:
                evidence_samples.append((eid, t.get("turn_id"),
                                         json.dumps(ev, ensure_ascii=False)[:400]))
        else:
            stats["no_evidence"] += 1

        # receipt content for feedback formulation
        if rec and isinstance(rec, dict):
            stats["receipt_parse_ok"] += 1
            for k in ("ok", "done", "stopped", "substeps", "obs",
                      "observation_id", "seconds"):
                if k in rec:
                    receipt_fields[k] += 1
            if len(receipt_field_examples) < 2:
                receipt_field_examples[eid] = {
                    k: rec.get(k) for k in ("ok", "done", "stopped",
                                            "observation_id")
                }
        elif rec is None and rr:
            stats["receipt_missing"] += 1

        prev_rec = rec

print()
print("=== turn-level evidence ===")
for k, v in sorted(stats.items()):
    print(f"{k:30s} {v:6d}  ({100*v/len(turns):.1f}%)")

print()
print("=== receipt fields present (among parse_ok) ===")
for k, v in sorted(receipt_fields.items()):
    print(f"{k:30s} {v:6d}")

print()
print("=== teacher text samples ===")
for s in teacher_text_samples:
    print(" ", s)
print()
print("=== evidence samples ===")
for s in evidence_samples:
    print(" ", s)
print()
print("=== receipt example fields ===")
for k, v in receipt_field_examples.items():
    print(" ", k, v)
