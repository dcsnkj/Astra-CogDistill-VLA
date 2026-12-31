#!/usr/bin/env python3
"""INDEPENDENT verification of cognition annotations (v2-cognition-2).

Deliberately does NOT import the generator: status is re-derived from the raw
receipt with separate logic, so a bug in generation cannot hide behind the same
bug in verification.

Checks
  A. contradiction: feedback says failed/stopped/partial/unknown but why claims
     success
  B. status correctness: re-derived status from raw receipt agrees with feedback
  C. observed grounding: every number/coord quoted in Observed must literally
     appear in the visible window of an allowed previous turn (no fabrication)
  D. observed leakage: evidence only from turns < current
  E. plan quality: has goal + subgoal + success check, and is not a bare action
     restatement
  F. feedback leakage: only turn-1
  G. record/episode/turn set identity with V2
"""
import json
import os
import re
import sys
from collections import Counter

P = "/path/to/workspace/Astra-CogDistill-VLA"
if not os.path.isdir(P):
    P = "/home/ma-user/work/liwenhao/<WORKSPACE_ID>/Astra-CogDistill-VLA"
DATA = os.path.join(P, "data/agent_sft_v2_A")
COG = os.path.join(P, "data/agent_sft_v2_A_cog")
VIS = 400
N_RECENT = 4


# --- independent status re-derivation (different code path than the builder) --
def status_from_raw(rec):
    if not isinstance(rec, dict):
        return "unknown"
    subs = rec.get("substeps") or []
    # flatten every ok flag we can see
    flags = []
    for s in subs:
        if isinstance(s, dict) and isinstance(s.get("ok"), bool):
            flags.append(s["ok"])
    stopped = rec.get("stopped")
    has_stop = isinstance(stopped, dict) and bool(stopped)
    top_ok = rec.get("ok")
    if False in flags:
        n_ok = sum(1 for f in flags if f)
        return "partial" if n_ok else "failed"
    if has_stop:
        return "stopped"
    if top_ok is False:
        return "failed"
    if top_ok is True:
        return "success"
    return "unknown"


def main():
    turns = {}
    order = {}
    for line in open(os.path.join(DATA, "turns.jsonl"), encoding="utf-8"):
        t = json.loads(line)
        turns[(t["episode_id"], t.get("turn_id"))] = t
        order.setdefault(t["episode_id"], []).append(t.get("turn_id"))
    for e in order:
        order[e].sort()

    cog = [json.loads(l) for l in open(os.path.join(COG, "cognition.jsonl"),
                                       encoding="utf-8")]

    print(f"[G] cog={len(cog)} v2_turns={len(turns)} "
          f"same_keys={set((c['episode_id'], c['turn_id']) for c in cog) == set(turns)}")
    issues = Counter()

    def visible(turn):
        te = (turn or {}).get("tool_execution") or {}
        rr = te.get("raw_results") or []
        if not rr or not isinstance(rr[0], dict):
            return ""
        tx = rr[0].get("result_texts") or []
        return (tx[0] if tx else "")[:VIS]

    why_success = re.compile(r"\bsucceeded\b", re.I)
    fb_bad = re.compile(r"\b(FAILED|STOPPED EARLY|PARTIALLY|unknown)\b", re.I)

    for c in cog:
        eid, tid = c["episode_id"], c["turn_id"]
        fb = c["blocks"]["feedback"]
        wh = c["blocks"]["why"]["text"]
        ob = c["blocks"]["observed"]

        # A. contradiction, judged against the INDEPENDENTLY derived status
        #    (keyword matching on wording is fragile: "no failed substep
        #    reported" is a success sentence). A contradiction exists iff the
        #    real previous outcome was NOT success while Why asserts success.
        prev_for_status = turns.get((eid, tid - 1))
        indep = status_from_raw(
            (((prev_for_status or {}).get("tool_execution") or {})
             .get("raw_results") or [{}])[0].get("receipt")
            if tid > 0 else None)
        claims_success = bool(re.search(
            r"\b(succeeded|completed successfully)\b", wh, re.I))
        if indep != "success" and claims_success:
            issues["A_contradiction"] += 1
            if issues["A_contradiction"] <= 3:
                print(f"    A contradiction {eid} t{tid}: indep={indep} "
                      f"why={wh[:110]}")

        # B. status correctness vs independent re-derivation
        prev_t = turns.get((eid, tid - 1))
        expect = status_from_raw(
            (((prev_t or {}).get("tool_execution") or {}).get("raw_results")
             or [{}])[0].get("receipt") if prev_t else None)
        if tid == 0 or prev_t is None:
            expect = "none"
        if fb.get("status") != expect:
            issues["B_status_mismatch"] += 1
            if issues["B_status_mismatch"] <= 3:
                print(f"    B mismatch {eid} t{tid}: fb={fb.get('status')} "
                      f"independent={expect}")

        # C/D. observed grounding + leakage
        src = ob.get("sub_source") or ob.get("source")
        if src in ("measure_points", "arm_state", "substep_arms"):
            m = re.search(r"turn_(\d+)\.", ob.get("evidence_ref", ""))
            ref_tid = int(m.group(1)) if m else -1
            if ref_tid >= tid:
                issues["D_observed_leak"] += 1
            # Every quoted number must correspond to a real number in that
            # turn's visible window. Compare NUMERICALLY with a rounding
            # tolerance: the builder formats to 3 decimals, so 0.3878 is
            # legitimately reported as 0.388.
            win = visible(turns.get((eid, ref_tid)))
            win_nums = [float(x) for x in
                        re.findall(r"-?\d+\.\d+", win)]
            miss = []
            for tok in re.findall(r"-?\d+\.\d{2,3}", ob["text"]):
                v = float(tok)
                if not any(abs(v - w) <= 1e-3 for w in win_nums):
                    miss.append(tok)
            if miss:
                issues["C_observed_ungrounded"] += 1
                if issues["C_observed_ungrounded"] <= 3:
                    print(f"    C ungrounded {eid} t{tid}: {miss[:3]}")
            # the reference turn must be within the visible history window
            if tid - ref_tid > N_RECENT:
                issues["D_observed_out_of_window"] += 1

        # E. plan quality
        pl = c["blocks"]["plan"]["text"]
        has_goal = "goal —" in pl
        has_sub = "subgoal —" in pl
        has_cond = "Success check —" in pl
        if not (has_goal and has_sub and has_cond):
            issues["E_plan_missing_parts"] += 1
        if re.match(r"^Plan: call `[a-z_]+` with \d+ step\(s\)", pl):
            issues["E_plan_restatement"] += 1

        # F. feedback leakage
        ref = fb.get("evidence_ref", "")
        m = re.search(r"turn_(\d+)\.", ref)
        if m and int(m.group(1)) >= tid:
            issues["F_feedback_leak"] += 1

    total = len(cog)
    print(f"\ntotal records: {total}")
    for k in ("A_contradiction", "B_status_mismatch", "C_observed_ungrounded",
              "D_observed_leak", "D_observed_out_of_window",
              "E_plan_missing_parts", "E_plan_restatement", "F_feedback_leak"):
        v = issues.get(k, 0)
        flag = "OK" if v == 0 else "FAIL"
        print(f"  {k:28s} {v:6d}  {flag}")

    cov = Counter()
    for c in cog:
        cov[c["blocks"]["observed"].get("sub_source")
            or c["blocks"]["observed"].get("source")] += 1
    print("\nobserved source mix:", dict(cov))
    unk = cov.get("images_only", 0) + cov.get("no_evidence", 0)
    print(f"observed UNKNOWN: {unk} ({100*unk/total:.1f}%)")
    print(f"observed evidence-backed: {total-unk} ({100*(total-unk)/total:.1f}%)")

    verdict = all(issues.get(k, 0) == 0 for k in
                  ("A_contradiction", "B_status_mismatch",
                   "C_observed_ungrounded", "D_observed_leak",
                   "D_observed_out_of_window", "E_plan_missing_parts",
                   "E_plan_restatement", "F_feedback_leak"))
    print("\nVERDICT:", "PASS" if verdict else "FAIL")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
