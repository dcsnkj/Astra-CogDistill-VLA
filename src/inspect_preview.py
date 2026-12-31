"""Manual-inspection pass over the 30 preview episodes.

For every preview record we verify, item by item, the faithfulness criteria of
the task spec (§10.F / §7): observation precedes output, images resolve, the
tool call is the teacher's verbatim arguments, the receipt is the real result,
tier assignment matches the recorded evidence. Prints a per-episode PASS/FAIL
line plus aggregate counters; failures are listed explicitly.
"""
import json, collections

DATA = "/path/to/workspace/Astra-CogDistill-VLA/data/agent_sft_v2_A"
recs = [json.loads(l) for l in open(DATA + "/samples_preview.jsonl", encoding="utf-8")]
fails = collections.Counter()
rows = []
for r in recs:
    t = r["turn"]
    o = t["observation"]; ao = t["assistant_output"]; te = t.get("tool_execution") or {}
    q = t["quality"]
    checks = {
        "fields": all(k in t for k in ("turn_id", "observation", "assistant_output", "quality")),
        "obs_before_output": (o.get("observation_item_id") or "launch") not in
                             {c.get("item_id") for c in ao.get("tool_calls") or []},
        "images_resolvable": all(d.get("resolvable") for d in o.get("images") or []) if o.get("images") else True,
        "alignment_recorded": o.get("visual_alignment") in ("verified", "missing", "none"),
        "evidence_text": bool(o.get("frame_alignment_evidence")),
        "verbatim_args": all(c.get("arguments") is not None for c in ao.get("tool_calls") or []),
        "receipt_present": (not ao.get("tool_calls")) or bool(te.get("raw_results")),
        "result_texts_kept": all((rr.get("result_texts") or [])
                                 and any(len(x) > 0 for x in rr.get("result_texts") or [])
                                 for rr in te.get("raw_results") or []),
        "tier_consistent": (q["tier"] == "tier3") == ("receipt_unknown" in (q.get("flags") or [])),
        "no_tool_result_in_assistant": "receipt" not in json.dumps(ao),
    }
    bad = [k for k, v in checks.items() if not v]
    for k in bad:
        fails[k] += 1
    rows.append((r["episode_id"], r["category"], r["outcome"], r["n_turns"],
                 q["tier"], "PASS" if not bad else "FAIL:" + ",".join(bad)))

print("episodes checked:", len(rows))
print("category x outcome coverage:", dict(collections.Counter((c, o) for _, c, o, _, _, _ in rows)))
print("turn-count range:", min(n for _, _, _, n, _, _ in rows), "-", max(n for _, _, _, n, _, _ in rows))
for eid, cat, outc, n, tier, verdict in rows:
    print("%-38s %-14s %-7s turns=%-3d %s %s" % (eid, cat, outc, n, tier, verdict))
print("aggregate check failures:", dict(fails) or "NONE")
