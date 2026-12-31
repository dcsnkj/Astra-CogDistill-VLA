"""Parse RoboDojo `run` step strings into structured atomic actions.

Grammar observed in the real data (all 2106 traces):
    <ARM> <verb> <operands...> [intent] [modifiers]
  ARM   : L | R | B           (left arm, right arm, both)
  verb  : ee   x,y,z [down<deg>] [plan|linear] [obs|...]
          d    dx,dy,dz [intent]
          open|close [key=value ...]
          width <mm>
          home
          hold [n]
          joints j0,...,j5
  intent: obs|grasp|transfer|contact|retreat|place|manipulate
  modifiers: plan, linear, gap>N, speed=...

Each parsed action becomes a dict with a `command` name that mirrors the official
`step` tool schema (move_ee / move_delta / gripper / home / hold / move_joints),
so the model learns a representation that the real controller accepts.

Nothing is fabricated: if a token cannot be parsed we keep the raw string and mark
`parsed=False` so it can be masked out of the action loss.
"""
from __future__ import annotations
import re
from typing import Any

INTENTS = {"obs", "grasp", "transfer", "contact", "retreat", "place",
           "manipulate", "observe"}
NUM3 = re.compile(r'^(-?\d*\.?\d+),(-?\d*\.?\d+),(-?\d*\.?\d+)$')
# label + offset form:  "lc+0,0,.04"  /  "twofix+0,0,.009"  /  "p4+0,0,.05"
LABELOFF = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*)\+(-?\d*\.?\d+),(-?\d*\.?\d+),(-?\d*\.?\d+)$')
TILT = re.compile(r'^tilt(-?\d+\.?\d*),(-?\d+\.?\d*)$')
DOWN = re.compile(r'^down(-?\d+\.?\d*)$')
GAP = re.compile(r'^gap[<>](\d+\.?\d*)$')
KV = re.compile(r'^([A-Za-z_]+)=(.*)$')


def _f(x: str) -> float:
    return float(x) if x not in ("", "-", ".") else 0.0


def parse_arm_step(text: str) -> dict[str, Any]:
    """Parse one `<ARM> ...` chunk into a structured action."""
    raw = text.strip()
    out: dict[str, Any] = {"raw": raw, "parsed": False, "arm": None,
                           "command": None, "args": {}, "intent": None}
    toks = raw.split()
    if not toks:
        return out
    if toks[0] in ("L", "R", "B"):
        out["arm"] = toks[0]
        toks = toks[1:]
    if not toks:
        return out

    verb = toks[0]
    mods, kvs, intent = [], {}, None
    nums3 = None
    joints = None
    width = None
    tail = []

    i = 0
    while i < len(toks):
        t = toks[i]
        m3 = NUM3.match(t)
        mlo = LABELOFF.match(t)
        mt = TILT.match(t)
        md = DOWN.match(t)
        mg = GAP.match(t)
        mk = KV.match(t)
        if m3 and nums3 is None and verb in ("ee", "d", "delta"):
            nums3 = [_f(x) for x in t.split(",")]
        elif mlo and verb in ("ee", "d", "delta") and "label" not in kvs:
            kvs["at"] = mlo.group(1)
            nums3 = [_f(mlo.group(2)), _f(mlo.group(3)), _f(mlo.group(4))]
        elif mt:
            mods.append(("tilt", [_f(mt.group(1)), _f(mt.group(2))]))
        elif md:
            mods.append(("down", _f(md.group(1))))
        elif mg:
            mods.append(("gap", float(mg.group(1))))
        elif mk:
            kvs[mk.group(1)] = mk.group(2)
        elif t in INTENTS:
            intent = "observe" if t == "obs" else t
        elif t in ("plan", "linear", "precision", "transit"):
            mods.append((t, True))
        elif t.startswith("down") and len(t) > 4:
            try:
                mods.append(("down", _f(t[4:])))
            except Exception:
                tail.append(t)
        elif t == "joints":
            jl = []
            for tj in toks[i + 1:]:
                try:
                    jl.append(float(tj))
                except Exception:
                    break
            joints = jl
            break
        elif t == "width":
            if i + 1 < len(toks):
                try:
                    width = float(toks[i + 1]); i += 1
                except Exception:
                    pass
        elif t == "hold":
            if i + 1 < len(toks) and toks[i + 1].isdigit():
                kvs["samples"] = int(toks[i + 1]); i += 1
        else:
            tail.append(t)
        i += 1

    if intent:
        out["intent"] = intent

    if verb == "ee" and nums3:
        args = {"position": nums3}
        for k, v in mods:
            if k == "down":
                args["rotation"] = {"down_deg": v}
            elif k == "tilt":
                args["rotation"] = {"tilt": v}
            elif k in ("plan", "linear"):
                args["mode"] = k
        args.update({k: v for k, v in kvs.items()})
        out.update(command="move_ee", args=args, parsed=True)
    elif verb in ("d", "delta") and nums3:
        args = {"dpos": nums3}
        for k, v in mods:
            if k == "down":
                args["drot_deg"] = None   # orientation delta not given
        args.update({k: v for k, v in kvs.items()})
        out.update(command="move_delta", args=args, parsed=True)
    elif verb in ("open", "close"):
        args = {"action": verb}
        args.update({k: v for k, v in kvs.items()})
        for k, v in mods:
            if k == "gap":
                args["gap_mm"] = v
        out.update(command="gripper", args=args, parsed=True)
    elif verb == "width" and width is not None:
        out.update(command="gripper", args={"action": "width", "width_mm": width},
                   parsed=True)
    elif verb == "home":
        out.update(command="home", args={}, parsed=True)
    elif verb == "hold":
        out.update(command="hold", args={"samples": kvs.get("samples", 1)}, parsed=True)
    elif verb == "joints" and joints:
        out.update(command="move_joints", args={"joints": joints}, parsed=True)

    if not out["parsed"] and tail:
        out["unparsed_tail"] = tail
    return out


def parse_run_steps(steps: list) -> list[dict[str, Any]]:
    """A run step may be a string ('L ee ... & R d ...') or a structured object."""
    parsed = []
    for s in steps or []:
        if isinstance(s, dict):
            # already structured: normalise the official `step` action object
            parsed.append({"raw": s, "parsed": True, "structured": True,
                           "arm": None, "command": s.get("do") or s.get("command"),
                           "args": s.get("args") or s, "intent": s.get("intent")})
            continue
        if not isinstance(s, str):
            continue
        # a measure step starts with '?'
        if s.strip().startswith("?"):
            parsed.append({"raw": s, "parsed": False, "measure": True,
                           "arm": None, "command": "measure", "args": {},
                           "intent": None})
            continue
        for chunk in s.split("&"):
            chunk = chunk.strip()
            if chunk:
                parsed.append(parse_arm_step(chunk))
    return parsed


if __name__ == "__main__":
    tests = [
        "B d 0,0,.05 retreat",
        "B close",
        "L ee .19090,-.08571,.045 down13.438 plan obs",
        "L ee .19090,-.08571,.019 manipulate",
        "B d .097262,.023239,0 manipulate",
        "L open support=flat surface below",
        "R width 30",
        "B home",
        "L hold",
    ]
    for t in tests:
        print(f"{t:52s} -> {parse_arm_step(t)}")
