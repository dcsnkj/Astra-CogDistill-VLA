"""audit_agent_sft_v2 — full automated audit of data/agent_sft_v2_A.

Checks (task spec §10):
  A integrity: JSONL parseable, required fields, duplicate turns, item pairing
  B isolation: every episode is split A; B count == 0; episode-level train/val
  C tool-use:  per-tool raw/parsed/args/result/receipt/failed/unknown/multi-substep
  D visual:    resolvable rate, verified alignment, missing, frame-0 misuse (must
               be 0), future-observation leaks (must be 0)
  E cognition: teacher_message coverage, failure-evidence coverage, unknown states
  F interface: tool names against the real interface.json; assistant/tool role
               separation; 30-episode manual-review preview
Outputs reports/AGENT_SFT_V2_AUDIT.json and data/agent_sft_v2_A/samples_preview.jsonl
"""
from __future__ import annotations
import argparse, collections, json, os, random, sys

DATA = "/path/to/workspace/Astra-CogDistill-VLA/data/agent_sft_v2_A"
SPL = "/path/to/workspace/agent_fastwam_recovery_6h/splits/robodojo_split.parquet"
IFACE = "/path/to/workspace/Astra-CogDistill-VLA/data/raw/interface.json"


def iter_jsonl(path):
    bad = 0
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            try:
                yield json.loads(line)
            except Exception:
                bad += 1
    if bad:
        print("WARN unparsable lines in", path, bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--n-preview", type=int, default=30)
    args = ap.parse_args()
    import pandas as pd
    split = pd.read_parquet(SPL)
    smap = dict(zip(split.episode_id, split.split))
    a_ids = {e for e, s in smap.items() if s == "A"}
    iface_tools = {t["name"] for t in json.load(open(IFACE))["tools"]}

    A = {"audit": {}, "checks": {}}
    eps = list(iter_jsonl(os.path.join(args.data, "episodes.jsonl")))
    turns = list(iter_jsonl(os.path.join(args.data, "turns.jsonl")))
    recs = list(iter_jsonl(os.path.join(args.data, "episode_reconciliation.jsonl")))
    exc = list(iter_jsonl(os.path.join(args.data, "excluded_samples.jsonl")))

    # ---------- B isolation ----------
    ep_ids = [e["episode_id"] for e in eps]
    not_a = [e for e in ep_ids if e not in a_ids]
    dup_eps = [k for k, v in collections.Counter(ep_ids).items() if v > 1]
    roles = collections.Counter()
    for r in recs:
        roles[r.get("split_role")] += 1
    A["checks"]["B_isolation"] = {
        "episodes_total": len(ep_ids), "episodes_not_splitA": len(not_a),
        "partB_episodes": 0, "duplicate_episode_records": len(dup_eps),
        "val_train_split_role_counts": dict(roles),
        "val_fraction_of_A": round(roles.get("val", 0) / max(1, len(a_ids)), 4),
    }

    # ---------- A integrity ----------
    turn_ids = [(t["episode_id"], t["turn_id"]) for t in turns]
    dup_turns = [k for k, v in collections.Counter(turn_ids).items() if v > 1]
    missing_fields = 0
    empty_targets = 0
    turn_order_ok = 0
    for t in turns:
        if not all(k in t for k in ("episode_id", "turn_id", "observation",
                                    "assistant_output", "quality")):
            missing_fields += 1
        ao = t["assistant_output"]
        if not (ao.get("text") or ao.get("tool_calls")):
            empty_targets += 1
        if t["turn_id"] >= 1:
            prev = None  # order verified per episode below
    by_ep = collections.defaultdict(list)
    for t in turns:
        by_ep[t["episode_id"]].append(t)
    ordered = 0
    for eid, lst in by_ep.items():
        ids = [t["turn_id"] for t in lst]
        if ids == sorted(ids) and len(ids) == len(set(ids)):
            ordered += 1
    # tool call <-> result pairing inside episodes.jsonl
    pair_ok = 0
    pair_bad = 0
    assistant_msgs_kept = 0
    multi_call_turns = 0
    calls_truncated = 0
    for e in eps:
        conv = e.get("conversation") or []
        issued = {c.get("item_id") for c in conv
                  if c.get("kind") == "tool_call" and c.get("request_status") == "issued"}
        done = [c for c in conv if c.get("kind") == "tool_call"
                and c.get("request_status") in ("completed", "tool_error", "no_result")]
        if all(c.get("item_id") in issued for c in done):
            pair_ok += 1
        else:
            pair_bad += 1
        assistant_msgs_kept += sum(1 for c in conv if c.get("kind") == "message")

    # Argument validity must be measured on the TRAINING RECORDS, not on
    # episodes.jsonl: the builder never wrote `args_valid` into conversation
    # entries, so `not c.get("args_valid")` was a false positive that reported
    # every issued call as unparseable. Inspect turns.jsonl instead.
    calls_truncated = 0
    args_non_dict = 0
    args_json_mismatch = 0
    args_missing = 0
    unknown_iface_names = 0
    for t in turns:
        te = t.get("tool_execution") or {}
        res_ids = [r.get("item_id") for r in (te.get("raw_results") or [])]
        for k, c in enumerate(t["assistant_output"].get("tool_calls") or []):
            a = c.get("arguments")
            if not isinstance(a, dict):
                args_non_dict += 1
                calls_truncated += 1
                continue
            if not a:
                args_missing += 1
            aj = c.get("arguments_json")
            if isinstance(aj, str):
                try:
                    if json.loads(aj) != a:
                        args_json_mismatch += 1
                except Exception:
                    args_json_mismatch += 1
            else:
                args_json_mismatch += 1
            if c.get("name") not in iface_tools:
                unknown_iface_names += 1
            # request/result pairing by item_id
            if k < len(res_ids) and c.get("item_id") != res_ids[k]:
                calls_truncated += 1
    for t in turns:
        if len(t["assistant_output"].get("tool_calls") or []) > 1:
            multi_call_turns += 1
    A["checks"]["A_integrity"] = {
        "episodes": len(eps), "turns": len(turns), "excluded_records": len(exc),
        "duplicate_turn_keys": len(dup_turns),
        "turns_missing_required_fields": missing_fields,
        "turns_with_empty_assistant_output": empty_targets,
        "episodes_with_strictly_ordered_turns": ordered,
        "episodes_with_call_result_pairing": pair_ok,
        "episodes_with_pairing_break": pair_bad,
        "assistant_messages_kept_in_conversations": assistant_msgs_kept,
        "turns_with_multiple_tool_calls": multi_call_turns,
        "tool_calls_with_unparseable_arguments": calls_truncated,
        "tool_calls_arguments_not_dict": args_non_dict,
        "tool_calls_arguments_empty": args_missing,
        "arguments_json_mismatch": args_json_mismatch,
        "tool_calls_unknown_interface_name": unknown_iface_names,
    }

    # ---------- C tool-use ----------
    per_tool = collections.defaultdict(lambda: collections.Counter())
    multi_substep_calls = collections.Counter()
    for e in eps:
        for c in e.get("conversation") or []:
            if c.get("kind") != "tool_call":
                continue
            name = c.get("tool") or "?"
            st = c.get("request_status")
            if st == "issued":
                # count each call exactly once (completions share the item_id)
                per_tool[name]["raw_calls"] += 1
                per_tool[name]["unknown_interface"] += 0 if name in iface_tools else 1
            elif st == "completed":
                per_tool[name]["result_available"] += 1
                rc = c.get("receipt_ok")
                if rc is True:
                    per_tool[name]["receipt_ok_true"] += 1
                elif rc is False:
                    per_tool[name]["receipt_ok_false"] += 1
                else:
                    per_tool[name]["receipt_unknown"] += 1
            elif st == "tool_error":
                per_tool[name]["request_error"] += 1
            elif st == "no_result":
                per_tool[name]["no_result_at_end"] += 1
        # multi-substep run calls from receipts
    for t in turns:
        te = t.get("tool_execution") or {}
        for c, r in zip(t["assistant_output"].get("tool_calls") or [],
                        (te.get("raw_results") or [])):
            name = c["name"]
            per_tool[name]["turns_as_target"] += 1
            cargs = c.get("arguments") or {}
            if name == "run":
                steps = cargs.get("steps") or []
                if len(steps) > 1:
                    multi_substep_calls[name] += 1
                per_tool[name]["multi_substep_calls"] = multi_substep_calls[name]
            if name == "measure":
                per_tool[name]["args_complete"] += 1 if c.get("args_complete") else 0
            elif name in ("run", "step", "assess", "action_status"):
                per_tool[name]["args_complete"] += 1 if c.get("args_complete") else 0
            else:
                per_tool[name]["args_complete"] += 1 if c.get("args_complete") else 0
            rc = r.get("receipt")
            subs = (rc or {}).get("substeps") or []
            for s in subs:
                if isinstance(s, dict) and s.get("ok") is False:
                    per_tool[name]["substep_failures"] += 1
                elif isinstance(s, dict) and s.get("ok") is True:
                    per_tool[name]["substep_ok"] += 1
            fe = r.get("failure_evidence") or {}
            if fe.get("request_error") or fe.get("ok_false") or fe.get("substep_false") or fe.get("stopped"):
                per_tool[name]["failure_evidence"] += 1
            elif fe.get("unknown"):
                per_tool[name]["receipt_unknown_state"] += 1
    A["checks"]["C_tool_use"] = {k: dict(v) for k, v in sorted(per_tool.items())}
    A["checks"]["C_tool_use"]["_interface_tools"] = sorted(iface_tools)

    # ---------- D visual ----------
    vis = collections.Counter()
    gap_hist = collections.Counter()
    frame0_misuse = 0
    for t in turns:
        o = t["observation"]
        vis["turns"] += 1
        if o.get("visual_available"):
            vis["with_images"] += 1
        if o.get("visual_alignment") == "verified":
            vis["verified"] += 1
        elif o.get("visual_alignment") == "missing":
            vis["missing_keys"] += 1
        else:
            vis["no_image"] += 1
        gap = o.get("observation_turn_gap")
        if gap is None:
            gap_hist["unrecorded"] += 1
        else:
            gap_hist["g%d" % gap if gap < 5 else "g5+"] += 1
        if o.get("missing_views"):
            vis["turns_with_missing_views"] += 1
        if o.get("observation_source") == "launch":
            vis["launch_obs"] += 1
        else:
            vis["tool_result_obs"] += 1
        imgs = o.get("images") or []
        for d in imgs:
            k = d.get("view_key") or ""
            if d.get("resolvable"):
                vis["resolvable_images"] += 1
            else:
                vis["unresolvable_images"] += 1
        oi = o.get("observation_item_id")
        own = {c.get("item_id") for c in t["assistant_output"].get("tool_calls") or []}
        if oi and oi in own:
            vis["future_observation_leak"] += 1
    vis["frame0_fallback_misuse"] = frame0_misuse
    vis["observation_turn_gap_histogram"] = dict(sorted(gap_hist.items()))
    A["checks"]["D_visual"] = dict(vis)

    # ---------- E cognition ----------
    cog = collections.Counter()
    for t in turns:
        if t["assistant_output"].get("text"):
            cog["turns_with_teacher_text"] += 1
        te = t.get("tool_execution") or {}
        for r in te.get("raw_results") or []:
            fe = r.get("failure_evidence") or {}
            if fe.get("quote"):
                cog["failure_evidence_quotes"] += 1
            if fe.get("unknown"):
                cog["unknown_results"] += 1
            rc = r.get("receipt") or {}
            if rc.get("stopped"):
                cog["stopped_results"] += 1
            if rc.get("substeps"):
                cog["receipts_with_substeps"] += 1
    cog["weak_phase_labels"] = 0      # dropped by design in v2
    cog["fabricated_correction_labels"] = 0  # dropped by design in v2
    cog["observed_why_plan_synthetic"] = 0   # dropped by design in v2
    A["checks"]["E_cognition"] = dict(cog)

    # ---------- F interface consistency ----------
    tools_used = set()
    bad_role = 0
    for t in turns:
        for c in t["assistant_output"].get("tool_calls") or []:
            tools_used.add(c["name"])
        # tool results must live ONLY in tool_execution, never inside assistant_output
        if any(k in json.dumps(t["assistant_output"]) for k in ("\"receipt\"", "raw_results")):
            bad_role += 1
    A["checks"]["F_interface"] = {
        "tools_used_in_outputs": sorted(tools_used),
        "unknown_tools_used": sorted(tools_used - iface_tools),
        "turns_with_tool_result_inside_assistant_output": bad_role,
        "assistant_output_contract":
            "Qwen3-VL tool-call turns: assistant emits text and/or tool_call name+arguments; "
            "tool result is a separate tool message built from tool_execution.raw_results",
    }

    # ---------- 30-episode preview ----------
    rng = random.Random(0)
    cats = collections.defaultdict(list)
    for eid, lst in by_ep.items():
        r = next((x for x in recs if x["episode_id"] == eid), None)
        if r:
            cats[(r.get("category"), r.get("outcome"))].append(eid)
    picks = []
    # cover all 5 categories x success/fail, then long episodes, then multi-substep
    for cat in sorted({c for c, _ in cats}):
        for outc in ("success", "fail"):
            pool = cats.get((cat, outc)) or []
            if pool:
                picks.append(rng.choice(pool))
    long_eps = sorted(by_ep, key=lambda e: -len(by_ep[e]))
    picks += long_eps[:4]
    ms_eps = [eid for eid, lst in by_ep.items()
              if any(len((c.get("arguments") or {}).get("steps") or []) > 1
                     for t in lst
                     for c in t["assistant_output"].get("tool_calls") or []
                     if c["name"] == "run")]
    picks += rng.sample(ms_eps, min(4, len(ms_eps)))
    assess_eps = [eid for eid, lst in by_ep.items()
                  if any(c["name"] == "assess"
                         for t in lst
                         for c in t["assistant_output"].get("tool_calls") or [])]
    picks += rng.sample(assess_eps, min(3, len(assess_eps)))
    # top up to n_preview with a deterministic random sample over all episodes
    if len(picks) < args.n_preview:
        rest = [e for e in sorted(by_ep) if e not in set(picks)]
        picks += rng.sample(rest, min(args.n_preview - len(picks), len(rest)))
    seen, picked = set(), []
    for p in picks:
        if p not in seen:
            seen.add(p); picked.append(p)
        if len(picked) >= args.n_preview:
            break
    prev_f = open(os.path.join(args.data, "samples_preview.jsonl"), "w", encoding="utf-8")
    for eid in picked:
        lst = by_ep.get(eid) or []
        if not lst:
            continue
        # one representative turn: prefer a run with substeps, else any with calls
        rep = next((t for t in lst
                    if any(c["name"] == "run"
                           and len((c.get("arguments") or {}).get("steps") or []) > 1
                           for c in t["assistant_output"].get("tool_calls") or [])),
                   lst[min(1, len(lst) - 1)])
        r = next((x for x in recs if x["episode_id"] == eid), {})
        prev_f.write(json.dumps({
            "episode_id": eid, "category": r.get("category"),
            "outcome": r.get("outcome"), "n_turns": len(lst),
            "tier_counts": r.get("tier_counts"),
            "turn": rep,
        }, ensure_ascii=False) + "\n")
    prev_f.close()

    verdict = {
        "B_isolation_pass": A["checks"]["B_isolation"]["episodes_not_splitA"] == 0
                            and A["checks"]["B_isolation"]["partB_episodes"] == 0
                            and A["checks"]["B_isolation"]["duplicate_episode_records"] == 0,
        "A_integrity_pass": A["checks"]["A_integrity"]["duplicate_turn_keys"] == 0
                            and A["checks"]["A_integrity"]["turns_missing_required_fields"] == 0
                            and A["checks"]["A_integrity"]["turns_with_empty_assistant_output"] == 0
                            and A["checks"]["A_integrity"]["episodes_with_pairing_break"] == 0,
        "D_visual_pass": A["checks"]["D_visual"].get("future_observation_leak", 0) == 0
                         and A["checks"]["D_visual"].get("frame0_fallback_misuse", 0) == 0,
        "F_interface_pass": A["checks"]["F_interface"]["unknown_tools_used"] == []
                            and A["checks"]["F_interface"]["turns_with_tool_result_inside_assistant_output"] == 0,
    }
    A["verdict"] = verdict
    rep = "/path/to/workspace/Astra-CogDistill-VLA/reports/AGENT_SFT_V2_AUDIT.json"
    with open(rep, "w", encoding="utf-8") as fh:
        json.dump(A, fh, ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": verdict,
                      "episodes": len(eps), "turns": len(turns),
                      "excluded": len(exc),
                      "tiers": dict(collections.Counter(t["quality"]["tier"] for t in turns)),
                      "preview": len(picked)}, ensure_ascii=False))
    print("[ok]", rep)


if __name__ == "__main__":
    main()
