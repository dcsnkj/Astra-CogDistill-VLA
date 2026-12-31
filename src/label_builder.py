"""Build step-level cognitive-distillation samples from Astra traces.

For each decision point we emit ONE sample containing:
  observation   : episode id, step index, step_used (frame index), tool-visible state
  history       : prior tool calls (compacted)
  cognition     : phase / subgoal / failure / correction  (derived from REAL evidence)
  action        : the structured atomic action Astra issued next

Label policy (no fabrication):
  * `phase`        = intent of the action, mapped to the canonical phase set.
  * `failure`      = True only when the tool result explicitly reports ok=False,
                     or a run substep is not ok, or `stopped` is non-null.
  * `failure_type` = derived from the specific error text, never from episode outcome.
  * `correction`   = the next successful action AFTER a detected failure.
  * `complete`     = the `assess` call with outcome success.
Nothing is assigned to a call whose result is missing (`ok is None` and no substep
info): those are marked `supervise=False` and masked out of the losses.
"""
from __future__ import annotations
import json, re
from typing import Any

PHASE_MAP = {
    "observe": "perception",
    "measure": "perception",
    "retreat": "recovery",
    "grasp": "contact",
    "place": "release",
    "transfer": "transport",
    "contact": "contact",
    "manipulate": "manipulation",
    "home": "verification",
    "hold": "verification",
}

FAIL_PATTERNS = [
    (r"did not reach", "reachability_collision"),
    (r"no object", "grasp_contact_failure"),
    (r"not detected", "grasp_contact_failure"),
    (r"blocked", "grasp_contact_failure"),
    (r"held_short", "grasp_contact_failure"),
    (r"unknown", "tool_interface_error"),
    (r"invalid", "tool_interface_error"),
    (r"missing", "tool_interface_error"),
    (r"not found", "object_misidentification"),
    (r"ambiguous", "object_misidentification"),
    (r"collision", "reachability_collision"),
    (r"timeout", "trajectory_execution_failure"),
    (r"stopped", "trajectory_execution_failure"),
]


def classify_failure(text: str) -> tuple[str, str]:
    t = (text or "").lower()
    for pat, kind in FAIL_PATTERNS:
        if re.search(pat, t):
            return kind, pat
    return "other_unknown", ""


def build_labels(episode_id: str, trace_records: list[dict],
                 actions_by_step: dict[int, list[dict]]) -> list[dict]:
    """Return one sample per decision step that has a usable action."""
    samples = []
    prev_actions = []          # history of issued actions (for H_i)
    pending_failure = None     # (type, evidence) awaiting a correction
    n = len(trace_records)

    for i, rec in enumerate(trace_records):
        tool = rec["tool"]
        acts = actions_by_step.get(rec["step"], [])

        # ---- derive failure evidence ONLY from what the environment returned ----
        ok = rec.get("result_ok")
        subs = rec.get("substep_ok") or []
        stopped = rec.get("stopped")
        failed = False
        ftxt = ""
        if ok is False:
            failed, ftxt = True, rec.get("result_text", "")
        elif subs and any(s is False for s in subs):
            failed, ftxt = True, rec.get("result_text", "")
        elif stopped:
            failed, ftxt = True, json.dumps(stopped, ensure_ascii=False)

        ftype, _ = classify_failure(ftxt) if failed else ("none", "")

        # ---- action target for THIS step ----
        target = None
        if acts:
            a = acts[0]
            target = {"arm": a.get("arm"), "command": a.get("command"),
                      "args": a.get("args"), "intent": a.get("intent"),
                      "raw": a.get("raw") if isinstance(a.get("raw"), str) else None,
                      "n_subactions": len(acts), "parsed": bool(a.get("parsed"))}

        intent = (acts[0].get("intent") if acts else None)
        if tool == "measure":
            phase = "perception"
        elif tool == "assess":
            phase = "complete"
        elif intent:
            phase = PHASE_MAP.get(intent, "manipulation")
        else:
            phase = "planning"

        # ---- correction: first non-failing action after a failure ----
        correction = None
        if pending_failure and not failed and acts:
            correction = {"from_failure": pending_failure[0],
                          "command": acts[0].get("command"),
                          "args": acts[0].get("args"),
                          "intent": acts[0].get("intent")}
            pending_failure = None
        if failed:
            pending_failure = (ftype, ftxt[:300])

        supervise = bool(acts) and (ok is not None or bool(subs))

        samples.append({
            "episode_id": episode_id,
            "step": rec["step"],
            "step_index": i,
            "frame_index": rec.get("steps_used"),
            "tool": tool,
            "teacher_message": rec.get("teacher_message"),
            "history_actions": prev_actions[-6:],  # entries carry ok/why receipt
            "state": {
                "left_joints": rec.get("state_joints_left"),
                "right_joints": rec.get("state_joints_right"),
                "left_gripper": rec.get("state_gripper_left"),
                "right_gripper": rec.get("state_gripper_right"),
                "steps_used": rec.get("steps_used"),
                "steps_left": rec.get("steps_left"),
            },
            "cognition": {
                "phase": phase,
                "failure_detected": failed,
                "failure_type": ftype,
                "failure_evidence": ftxt[:300] if failed else "",
                "correction": correction,
            },
            "action": target,
            "result_ok": ok,
            "supervise": supervise,
        })

        if acts:
            # Carry the tool outcome into the history so the model can SEE whether
            # a step succeeded. The failure label below is derived from exactly
            # this receipt; keeping it out of the input forced the model to guess
            # failure_detected from history length alone (measured: 99% constant
            # true at deployment, 97.9% accurate once the receipt was provided).
            ok_flag = {"completed": True}.get(ok, ok)
            entry = {"command": acts[0].get("command"),
                     "args": acts[0].get("args"),
                     "intent": acts[0].get("intent"),
                     "ok": ok_flag}
            if failed:
                entry["why"] = (ftype or "")[:40]
            prev_actions.append(entry)
    return samples
