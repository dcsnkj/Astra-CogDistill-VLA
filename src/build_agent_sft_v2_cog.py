#!/usr/bin/env python3
"""Build cognition annotations (v2-cognition-2) for the V2 dataset.

Fixes four defects found in v2-cognition-1:

  A. Feedback/Why contradiction (2,984 turns). Root cause: why_text only looked
     at substep `ok` flags and ignored `stopped` and top-level `ok=false`, so a
     stopped/failed run was reported as "succeeded". Now BOTH blocks derive from
     one explicit status classification (success/failed/partial/stopped/unknown)
     and Why branches on that status, so it cannot contradict Feedback.

  B. Observed was UNKNOWN for 57.1% of turns merely because the teacher wrote no
     `evidence` string. But the data carries real observable state: the previous
     tool result the model receives contains measure points with xyz, and for
     observe/step it contains full arm state (tcp, gripper, gap_mm, joints).
     Observed now uses layered evidence: teacher evidence > measure points >
     arm state > image metadata only. UNKNOWN remains only when nothing is
     genuinely observable.

  C. Plan was a pure restatement of the tool call (100%). Now it carries task
     goal, current subgoal, strategy and success condition, all derived from the
     real action verbs and the real episode goal.

  D. Why was a fixed template. Now it branches on status and names the concrete
     subgoal / remaining work / correction.

Only evidence that is actually visible to the model is used. V2 renders each
tool result as {"status", "result": first 400 chars}, so arm state / measure
points are used only when they fall inside that visible window; otherwise the
block degrades to the next evidence layer instead of inventing content.

Writes data/agent_sft_v2_A_cog/ (sidecar only). Never touches V2 data.
"""
import json
import os
import re
import time

P = "/path/to/workspace/Astra-CogDistill-VLA"
if not os.path.isdir(P):
    P = "/home/ma-user/work/liwenhao/<WORKSPACE_ID>/Astra-CogDistill-VLA"
DATA = os.path.join(P, "data/agent_sft_v2_A")
OUT = os.path.join(P, "data/agent_sft_v2_A_cog")
os.makedirs(OUT, exist_ok=True)

VISIBLE_CHARS = 400          # V2's receipt digest window
VERSION = "v2-cognition-2"

# verb -> (subgoal phrase, success condition)
VERB_INFO = {
    "retreat": ("clear the gripper away from the workspace so the next move is "
                "unobstructed",
                "both arms report reached with no collision"),
    "plan obs": ("move to a vantage point that exposes the target",
                 "the arm reports reached at the observation pose"),
    "obs": ("observe the target and confirm its current position",
            "a fresh observation is returned for the target"),
    "close": ("close the gripper to secure the grasp",
              "gripper reports closed and the object stays with the fingers"),
    "grasp": ("grasp the target object",
              "gripper closed and the object follows the arm"),
    "open": ("open the gripper to release the object",
             "gripper reports open and the object is released"),
    "release": ("release the object at its destination",
                "the object rests at the target with no gripper contact"),
    "transfer": ("carry the held object to the target location",
                 "the object arrives above the destination"),
    "place": ("place the object onto the target",
              "the object rests at the destination position"),
    "manipulate": ("adjust the object in place",
                   "the object moves to the intended local pose"),
    "align": ("align the object with its reference",
              "the object edges line up with the reference"),
    "push": ("push the object toward the target",
             "the object reaches the target region"),
    "lift": ("lift the object off the support",
             "the object clears the support surface"),
    "insert": ("insert the object into the receptacle",
               "the object is seated in the receptacle"),
    "pour": ("pour the contents into the receptacle",
             "the contents land inside the receptacle"),
    "press": ("press the object into position",
              "the object seats under contact"),
    "hold": ("hold the current pose",
             "the arm reports reached with no drift"),
    "home": ("return both arms to home",
             "both arms report reached at home"),
    "pick": ("pick up the target object",
             "gripper closed on the object"),
}

ARM_WORD = {"L": "left arm", "R": "right arm", "B": "both arms"}


# ---------------------------------------------------------------- receipt --
def classify(rec):
    """Classify a real receipt into an explicit execution status.

    Returns dict(status, done, total, failed[], stopped_at, stopped_reason,
                 ok, reasons[]).
    status in {success, failed, partial, stopped, unknown}.
    """
    if not isinstance(rec, dict):
        return {"status": "unknown", "done": None, "total": None, "failed": [],
                "stopped_at": None, "stopped_reason": None, "ok": None,
                "reasons": []}
    ok = rec.get("ok")
    done = rec.get("done")
    stopped = rec.get("stopped")
    subs = rec.get("substeps") or []
    fails = [s for s in subs if s.get("ok") is False]
    total = len(subs) if subs else (done if isinstance(done, int) else None)

    reasons = []
    for s in fails:
        for side in ("left", "right"):
            a = (s.get("arms") or {}).get(side) or {}
            bits = []
            if a.get("outcome") and a.get("outcome") != "reached":
                bits.append(str(a["outcome"]))
            if a.get("reached") is False:
                bits.append("not reached")
            if a.get("pos_err_mm") is not None:
                bits.append("err=%.1fmm" % a["pos_err_mm"])
            if a.get("stop_reason"):
                bits.append(str(a["stop_reason"]))
            if bits:
                reasons.append("%s %s" % (side, ", ".join(bits)))

    stopped_at = stopped.get("at") if isinstance(stopped, dict) else None
    stopped_reason = stopped.get("reason") if isinstance(stopped, dict) else None

    if fails:
        n_ok = sum(1 for s in subs if s.get("ok") is True)
        st = "partial" if n_ok > 0 and total and n_ok < total else "failed"
    elif isinstance(stopped, dict) and stopped:
        st = "stopped"
    elif ok is False:
        st = "failed"
    elif ok is True:
        st = "success"
    else:
        st = "unknown"
    return {"status": st, "done": done, "total": total, "failed": fails,
            "stopped_at": stopped_at, "stopped_reason": stopped_reason,
            "ok": ok, "reasons": reasons}


def _first_receipt(turn):
    te = (turn or {}).get("tool_execution") or {}
    rr = te.get("raw_results") or []
    rec = rr[0].get("receipt") if rr and isinstance(rr[0], dict) else None
    return rec if isinstance(rec, dict) else None


def _raw_text(turn):
    te = (turn or {}).get("tool_execution") or {}
    rr = te.get("raw_results") or []
    if not rr or not isinstance(rr[0], dict):
        return ""
    texts = rr[0].get("result_texts") or []
    return texts[0] if texts else ""


def visible_window(turn):
    """Exactly what V2 puts in the model's context for this tool result."""
    text = _raw_text(turn)
    return text[:VISIBLE_CHARS]


def _tool_of(turn):
    tcs = ((turn or {}).get("assistant_output") or {}).get("tool_calls") or []
    return tcs[0].get("name") if tcs else "message"


# --------------------------------------------------------------- Feedback --
def feedback_block(prev):
    """Feedback = the real outcome of the previous tool execution."""
    if prev is None:
        return {"text": "NONE: first decision of this episode, so there is no "
                        "previous tool execution to report.",
                "source": "trace_annotated", "status": "none",
                "evidence_ref": "none(first_turn)"}
    rec = _first_receipt(prev)
    c = classify(rec)
    tool = _tool_of(prev)
    ref = "turn_%s.tool_execution.receipt" % prev.get("turn_id")
    if c["status"] == "unknown":
        return {"text": "Previous `%s` returned no parsed execution receipt, so "
                        "its outcome is unknown." % tool,
                "source": "trace_annotated", "status": "unknown",
                "evidence_ref": ref}
    # receipts without substep arrays (measure / assess / observe) carry no
    # done/total counts -- never print "None of None".
    no_counts = c["total"] is None
    if c["status"] == "success":
        if no_counts:
            txt = ("Previous `%s` completed successfully (ok=true, no stop, no "
                   "failed substep reported)." % tool)
        else:
            txt = ("Previous `%s` completed successfully: %s of %s substeps ok, "
                   "no stop and no unreached target."
                   % (tool, c["done"] if c["done"] is not None else c["total"],
                      c["total"]))
    elif c["status"] == "partial":
        txt = ("Previous `%s` was PARTIALLY executed: %s of %s substeps "
               "succeeded and %d failed (%s)."
               % (tool, c["done"], c["total"], len(c["failed"]),
                  "; ".join(c["reasons"]) or "no reason recorded"))
    elif c["status"] == "stopped":
        txt = ("Previous `%s` STOPPED EARLY at substep %s after %s of %s "
               "substeps. Reason recorded: %s."
               % (tool, c["stopped_at"], c["done"], c["total"],
                  c["stopped_reason"] or "not stated"))
    else:  # failed
        if no_counts:
            txt = ("Previous `%s` FAILED: the tool returned ok=false and no "
                   "substep detail." % tool)
        else:
            txt = ("Previous `%s` FAILED: ok=false after %s of %s substeps "
                   "(%s)." % (tool, c["done"], c["total"],
                              "; ".join(c["reasons"])
                              or "no per-arm reason recorded"))
    return {"text": txt, "source": "trace_annotated", "status": c["status"],
            "evidence_ref": ref}


# --------------------------------------------------------------- Observed --
def _points_from_visible(vis):
    """Measure points inside the model-visible window (real xyz)."""
    if '"points"' not in vis:
        return []
    try:
        obj = json.loads(vis)
    except Exception:
        return []
    pts = obj.get("points") or []
    out = []
    for p in pts:
        if not isinstance(p, dict):
            continue
        xyz = p.get("xyz")
        if not (isinstance(xyz, list) and len(xyz) >= 3):
            continue
        out.append({"id": p.get("id"), "arm": p.get("arm"),
                    "target": p.get("target"), "cam": p.get("cam"),
                    "xyz": [round(float(v), 4) for v in xyz[:3]],
                    "as": p.get("as")})
    return out


def _arms_from_visible(vis):
    """Arm state inside the visible window (tcp / gripper / gap / joints)."""
    if "tcp" not in vis:
        return None
    m = re.search(r'"arms"\s*:\s*(\{.*)', vis, re.S)
    if not m:
        # observe-style receipts put arms at the top level
        m = re.search(r'"arms"\s*:\s*(\{.*)', vis, re.S)
    if not m:
        return None
    frag = m.group(1)
    # try progressively shorter prefixes so a truncated JSON can still parse
    for cut in range(len(frag), 0, -1):
        chunk = frag[:cut]
        depth = 0
        end = None
        for i, ch in enumerate(chunk):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            continue
        try:
            return json.loads(chunk[:end])
        except Exception:
            continue
    return None


def observed_block(cur, recent):
    """Observed = facts available at decision time, layered by evidence quality.

    `recent` is the list of previous turns still rendered verbatim in V2's
    context window (most recent last). Evidence may come from ANY of them: the
    model sees all of those tool results, so quoting them is not leakage.
    """
    # layer 1: teacher's own recorded evidence for this turn
    tcs = ((cur.get("assistant_output") or {}).get("tool_calls") or [])
    for tc in tcs:
        ev = (tc.get("arguments") or {}).get("evidence")
        if ev:
            if isinstance(ev, dict):
                parts = ["%s: %s" % (k, v) for k, v in ev.items() if v]
                body = "; ".join(parts)
            else:
                body = str(ev)
            return {"text": "Observed: " + body, "source": "original_teacher",
                    "evidence_ref": "assistant_output.tool_calls[].arguments.evidence"}

    # walk the visible history window from most recent backwards
    cur_tid = cur.get("turn_id")
    for prev in reversed(recent or []):
        vis = visible_window(prev)
        tid = prev.get("turn_id")
        # how to refer to the source turn without pretending it is the latest
        if tid == cur_tid - 1:
            where = "the last tool result"
        else:
            where = "the tool result of t%s" % tid

        # layer 2: measure points (real object coordinates)
        pts = _points_from_visible(vis)
        if pts:
            bits = []
            for p in pts[:4]:
                lab = p.get("as") or p.get("id") or "point"
                cam = p.get("cam") or "cam"
                x, y, z = p["xyz"]
                bits.append("%s at xyz[%.3f, %.3f, %.3f] in %s"
                            % (lab, x, y, z, cam))
            more = "" if len(pts) <= 4 else " (+%d more points)" % (len(pts) - 4)
            return {"text": "Observed: object positions measured in %s — "
                            % where + "; ".join(bits) + more,
                    "source": "trace_annotated",
                    "sub_source": "measure_points",
                    "evidence_ref": "turn_%s.measure.points" % tid}

        # layer 3: arm state (gripper / gap / tcp / joints)
        arms = _arms_from_visible(vis)
        if arms:
            bits = []
            for side in ("left", "right"):
                a = arms.get(side) or {}
                if not a:
                    continue
                b = []
                if a.get("gripper"):
                    b.append("gripper %s" % a["gripper"])
                if a.get("gap_mm") is not None:
                    b.append("gap %.1fmm" % a["gap_mm"])
                tcp = a.get("tcp")
                if isinstance(tcp, list) and len(tcp) >= 3:
                    b.append("tcp[%.3f, %.3f, %.3f]"
                             % (float(tcp[0]), float(tcp[1]), float(tcp[2])))
                if b:
                    bits.append("%s %s" % (side, ", ".join(b)))
            if bits:
                return {"text": "Observed: robot state reported in %s — "
                                % where + "; ".join(bits),
                        "source": "trace_annotated", "sub_source": "arm_state",
                        "evidence_ref": "turn_%s.obs.arms" % tid}

        # layer 4: per-arm reach outcome + error from a visible `run` step
        sub = _substep_arms_from_visible(vis)
        if sub:
            return {"text": "Observed: the motion reported in %s — " % where
                            + sub,
                    "source": "trace_annotated",
                    "sub_source": "substep_arms",
                    "evidence_ref": "turn_%s.substeps[].arms" % tid}

    # layer 5: only images, no textual state
    imgs = ((cur.get("observation") or {}).get("images") or [])
    if imgs:
        return {"text": "UNKNOWN: insufficient current visual/state evidence "
                        "(%d camera view(s) attached, no textual state in the "
                        "last tool results)." % len(imgs),
                "source": "none", "sub_source": "images_only",
                "unknown_reason": "images attached but no describable state",
                "evidence_ref": "observation.images"}
    return {"text": "UNKNOWN: insufficient current visual/state evidence.",
            "source": "none", "sub_source": "no_evidence",
            "unknown_reason": "no evidence layer available",
            "evidence_ref": "none"}


def _substep_arms_from_visible(vis):
    """Extract per-arm reached/pos_err from a visible `run` substep list."""
    if '"arms"' not in vis or '"outcome"' not in vis:
        return ""
    bits = []
    for side in ("left", "right"):
        m = re.search(r'"%s"\s*:\s*\{[^{}]*?"outcome"\s*:\s*"([a-z_]+)"'
                      r'[^{}]*?\}' % side, vis)
        if not m:
            continue
        outcome = m.group(1)
        err = re.search(r'"%s"\s*:\s*\{[^{}]*?"pos_err_mm"\s*:\s*([0-9.]+)'
                        % side, vis)
        b = "%s %s" % (side, outcome)
        if err:
            b += " (err %.1fmm)" % float(err.group(1))
        bits.append(b)
    return "; ".join(bits)


# -------------------------------------------------------------------- Why --
def _subgoal_of(turn):
    """Short phrase for what this turn's action is trying to achieve."""
    tcs = ((turn or {}).get("assistant_output") or {}).get("tool_calls") or []
    if not tcs:
        return "report the current status without moving the robot", None
    tool = tcs[0].get("name")
    args = tcs[0].get("arguments") or {}
    steps = args.get("steps") or []
    for s in steps:
        s = str(s)
        for v in VERB_INFO:
            if v in s:
                return VERB_INFO[v][0], v
    return ("gather information by re-observing the scene with `%s`" % tool), None


def why_block(prev, cur, fb, obs, goal):
    """Why = the evidence-backed reason for the current decision."""
    c = classify(_first_receipt(prev)) if prev is not None else None
    subgoal, verb = _subgoal_of(cur)
    cur_tool = _tool_of(cur)
    obs_short = (obs or {}).get("text", "")
    obs_known = not obs_short.startswith("UNKNOWN")
    goal_short = (goal or "").rstrip(".")

    if c is None:
        parts = ["Why: this is the first decision of the episode, so the "
                 "action is chosen purely from the task and the current view."]
        if goal_short:
            parts.append("The task is to %s." % goal_short[0].lower()
                         + goal_short[1:])
        if obs_known:
            parts.append("The current observation supports starting with %s." %
                         subgoal)
        else:
            parts.append("No prior execution exists to react to; the choice "
                         "starts the task with %s." % subgoal)
        return {"text": " ".join(parts), "source": "trace_annotated",
                "evidence_ref": "turn_%s_action + instruction" % cur.get("turn_id")}

    st = c["status"]
    if st == "success":
        txt = ("Why: the previous `%s` succeeded (%s/%s substeps), so %s is now "
               "warranted to %s." % (_tool_of(prev), c["done"], c["total"],
                                     "calling `%s`" % cur_tool, subgoal))
        if obs_known:
            txt += " The observation is consistent with that progress."
        if c["done"] is not None and c["total"] and c["done"] >= c["total"]:
            txt += (" All requested substeps of that call completed, so the next "
                    "step can move the task forward.")
        return {"text": txt, "source": "trace_annotated",
                "evidence_ref": "turn_%s_receipt(success) + turn_%s_action"
                                % (prev.get("turn_id"), cur.get("turn_id"))}

    if st == "partial":
        txt = ("Why: the previous `%s` only partially completed (%s/%s "
               "substeps, %d failed: %s), so the remaining work must be "
               "addressed before advancing — this turn uses `%s` to %s."
               % (_tool_of(prev), c["done"], c["total"], len(c["failed"]),
                  "; ".join(c["reasons"]) or "no reason recorded",
                  cur_tool, subgoal))
        return {"text": txt, "source": "trace_annotated",
                "evidence_ref": "turn_%s_receipt(partial) + turn_%s_action"
                                % (prev.get("turn_id"), cur.get("turn_id"))}

    if st == "stopped":
        txt = ("Why: the previous `%s` was stopped by the executor at substep %s "
               "(%s), so the intended motion did not finish; this turn uses "
               "`%s` to %s instead of assuming the earlier step was completed."
               % (_tool_of(prev), c["stopped_at"],
                  c["stopped_reason"] or "reason not stated",
                  cur_tool, subgoal))
        return {"text": txt, "source": "trace_annotated",
                "evidence_ref": "turn_%s_receipt(stopped) + turn_%s_action"
                                % (prev.get("turn_id"), cur.get("turn_id"))}

    if st == "failed":
        txt = ("Why: the previous `%s` failed (%s), so the plan has to be "
               "corrected; this turn uses `%s` to %s, which addresses the "
               "reported failure rather than repeating it."
               % (_tool_of(prev), "; ".join(c["reasons"]) or "ok=false",
                  cur_tool, subgoal))
        return {"text": txt, "source": "trace_annotated",
                "evidence_ref": "turn_%s_receipt(failed) + turn_%s_action"
                                % (prev.get("turn_id"), cur.get("turn_id"))}

    return {"text": ("Why: the previous execution outcome is unknown, so the "
                     "decision cannot rely on a success or failure claim; this "
                     "turn conservatively uses `%s` to %s." % (cur_tool, subgoal)),
            "source": "trace_annotated",
            "evidence_ref": "turn_%s_receipt(unknown) + turn_%s_action"
                            % (prev.get("turn_id"), cur.get("turn_id"))}


# ------------------------------------------------------------------- Plan --
def plan_block(cur, goal):
    """Plan = task goal + current subgoal + strategy + success condition."""
    tcs = ((cur.get("assistant_output") or {}).get("tool_calls") or [])
    goal_short = (goal or "").rstrip(".")
    if not tcs:
        return {"text": ("Plan: goal — %s. Current step — report status only, "
                         "no tool action is taken this turn."
                         % (goal_short or "continue the task")),
                "source": "trace_annotated",
                "evidence_ref": "turn_%s_action(none)" % cur.get("turn_id")}
    tool = tcs[0].get("name")
    args = tcs[0].get("arguments") or {}
    steps = [str(s) for s in (args.get("steps") or [])]

    verbs, arms = [], []
    for s in steps:
        for v in VERB_INFO:
            if v in s:
                if v not in verbs:
                    verbs.append(v)
                break
        m = re.match(r"^\s*([LRB])\b", s)
        if m and m.group(1) not in arms:
            arms.append(m.group(1))

    subgoal = VERB_INFO[verbs[0]][0] if verbs else "gather information with `%s`" % tool
    strat = []
    if arms:
        strat.append("using " + " and ".join(ARM_WORD.get(a, a) for a in arms))
    if len(verbs) > 1:
        strat.append("in order: " + " → ".join(verbs[:5]))
    elif verbs:
        strat.append("via %s" % verbs[0])
    strat.append("%d commanded step(s)" % len(steps) if steps else "tool `%s`" % tool)

    if verbs:
        cond = VERB_INFO[verbs[-1]][1]
    elif tool == "measure":
        cond = "the tool returns points with xyz for the requested labels"
    elif tool == "assess":
        cond = "the assess call returns an agent_claim backed by evidence"
    elif tool == "observe":
        cond = "a fresh observation id is returned for the scene"
    elif tool == "action_status":
        cond = "the action id resolves to a known status"
    else:
        cond = "the tool reports ok with all substeps reached"

    txt = ("Plan: goal — %s. Current subgoal — %s. Strategy — %s. "
           "Success check — %s." % (goal_short or "continue the task",
                                     subgoal, ", ".join(strat), cond))
    return {"text": txt, "source": "trace_annotated",
            "evidence_ref": "turn_%s_action + instruction" % cur.get("turn_id")}


# ------------------------------------------------------------------- main --
def main():
    eps = {}
    for line in open(os.path.join(DATA, "episodes.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        eps[e["episode_id"]] = e

    turns = [json.loads(l) for l in open(os.path.join(DATA, "turns.jsonl"),
                                         encoding="utf-8")]
    by_ep = {}
    for t in turns:
        by_ep.setdefault(t["episode_id"], []).append(t)
    for k in by_ep:
        by_ep[k].sort(key=lambda t: t.get("turn_id") or 0)

    cov = {"feedback": {}, "observed": {}, "why": {}, "plan": {}}
    status_hist = {}
    n = 0
    path = os.path.join(OUT, "cognition.jsonl")
    tmp = path + ".tmp"
    N_RECENT = 4          # V2 renders the last 4 turns verbatim in context
    with open(tmp, "w", encoding="utf-8") as fh:
        for eid, ts in sorted(by_ep.items()):
            goal = str((eps.get(eid) or {}).get("instruction") or "").strip()
            for i, t in enumerate(ts):
                recent = ts[max(0, i - N_RECENT):i]
                prev = recent[-1] if recent else None
                fb = feedback_block(prev)
                ob = observed_block(t, recent)
                wh = why_block(prev, t, fb, ob, goal)
                pl = plan_block(t, goal)
                blocks = {"feedback": fb, "observed": ob, "why": wh,
                          "plan": pl}
                for name, b in blocks.items():
                    key = b.get("sub_source") or b.get("source")
                    cov[name][key] = cov[name].get(key, 0) + 1
                status_hist[fb["status"]] = status_hist.get(fb["status"], 0) + 1
                fh.write(json.dumps({
                    "episode_id": eid,
                    "turn_id": t.get("turn_id"),
                    "split_role": (eps.get(eid) or {}).get("split_role"),
                    "blocks": blocks,
                    "teacher_text": ((t.get("assistant_output") or {})
                                     .get("text")),
                    "n_tool_calls": len(((t.get("assistant_output") or {})
                                         .get("tool_calls") or [])),
                    "tool_names": [c.get("name") for c in
                                   (((t.get("assistant_output") or {})
                                     .get("tool_calls") or []))],
                    "feedback_status": fb["status"],
                }, ensure_ascii=False) + "\n")
                n += 1
    os.replace(tmp, path)

    manifest = {
        "dataset": "agent_sft_v2_A_cog",
        "parent": "agent_sft_v2_A",
        "version": VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "records": n,
        "block_order": ["feedback", "observed", "why", "plan", "action"],
        "feedback_status_histogram": status_hist,
        "coverage": cov,
        "rules": {
            "feedback": "status classification (success/failed/partial/stopped/"
                        "unknown) from the real previous receipt",
            "observed": "layers: teacher evidence > measure points (xyz) > "
                        "arm state > images-only UNKNOWN",
            "why": "branches on feedback status; never claims success when the "
                   "status is not success",
            "plan": "goal + subgoal + strategy + success condition from real "
                    "action verbs",
        },
    }
    json.dump(manifest, open(os.path.join(OUT, "manifest_cog.json"), "w"),
              indent=2, ensure_ascii=False)
    json.dump(cov, open(os.path.join(OUT, "coverage_report.json"), "w"),
              indent=2, ensure_ascii=False)
    print("wrote", path, "records:", n)
    print("feedback status:", status_hist)
    for k in ("feedback", "observed", "why", "plan"):
        print(f"{k}:", cov[k])


if __name__ == "__main__":
    main()
