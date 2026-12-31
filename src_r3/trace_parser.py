"""Parse RoboDojo codex trace event streams into step-level records.

Every decision point is an `mcp_tool_call` item. From each we recover:
  * the tool name and arguments the teacher issued,
  * the tool result (and whether it reported ok=False),
  * the follow-up observation embedded in `run` results (joints/tcp/gripper),
  * the teacher's public message text around the call.

We never invent continuous actions. The only true robot state numbers we can
recover are the joint vectors echoed back in tool results; those are recorded
as `state_joints_left/right` together with their provenance.
"""
from __future__ import annotations
import gzip, json, os, re
from typing import Any


def _load_gz(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _unwrap_result(item: dict) -> tuple[str, bool | None]:
    """Flatten the MCP result into (text, ok_flag)."""
    res = item.get("result") or {}
    parts = res.get("content") or []
    texts = []
    for p in parts:
        if isinstance(p, dict) and p.get("type") == "text":
            texts.append(p.get("text", ""))
        elif isinstance(p, dict) and p.get("type", "").startswith("image"):
            texts.append("<image>")
    raw = "\n".join(texts)
    ok = None
    # result payloads are JSON with an "ok" field at the top level
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and "ok" in obj:
            ok = bool(obj["ok"])
    except Exception:
        m = re.search(r'"ok"\s*:\s*(true|false)', raw)
        if m:
            ok = m.group(1) == "true"
    return raw, ok


def _deepest_json(raw: str) -> dict:
    """Return the innermost JSON object we can parse from a tool result."""
    try:
        obj = json.loads(raw)
    except Exception:
        return {}
    # some results wrap their payload as content[0].text again
    for _ in range(3):
        if isinstance(obj, dict) and isinstance(obj.get("content"), list) \
                and obj["content"] and isinstance(obj["content"][0], dict) \
                and "text" in obj["content"][0]:
            try:
                obj = json.loads(obj["content"][0]["text"])
                continue
            except Exception:
                break
        break
    return obj if isinstance(obj, dict) else {}


def _extract_obs(obj: dict) -> dict | None:
    """Pull the observation block that `run` echoes back after execution."""
    o = obj.get("obs")
    return o if isinstance(o, dict) else None


def parse_trace(path: str, episode_id: str) -> list[dict]:
    """Return one record per completed mcp_tool_call, in order."""
    rows = _load_gz(path)
    out = []
    pending_msg = None
    step = 0
    for r in rows:
        if r.get("type") != "item.completed":
            continue
        it = r.get("item") or {}
        t = it.get("type")
        if t == "agent_message":
            pending_msg = (it.get("text") or "").strip()
            continue
        if t != "mcp_tool_call":
            continue
        tool = it.get("tool")
        args = it.get("arguments") or {}
        raw, ok = _unwrap_result(it)
        obj = _deepest_json(raw)
        obs = _extract_obs(obj)

        rec = {
            "episode_id": episode_id,
            "step": step,
            "item_id": it.get("id"),
            "server": it.get("server"),
            "tool": tool,
            "arguments": args,
            "arguments_json": json.dumps(args, ensure_ascii=False, sort_keys=True),
            "result_ok": ok,
            "result_text": raw[:6000],
            "teacher_message": pending_msg,
            "n_images_in_result": raw.count("<image>"),
        }
        if obs:
            arms = obs.get("arms") or {}
            for arm in ("left", "right"):
                a = arms.get(arm) or {}
                rec[f"state_joints_{arm}"] = a.get("joints")
                rec[f"state_tcp_{arm}"] = a.get("tcp")
                rec[f"state_gripper_{arm}"] = a.get("gripper")
                rec[f"state_gap_mm_{arm}"] = a.get("gap_mm")
            rec["steps_used"] = obs.get("steps_used")
            rec["steps_left"] = obs.get("steps_left")
            rec["observation_id_after"] = obs.get("observation_id")
        # keep per-substep outcomes from `run`
        subs = obj.get("steps")
        if isinstance(subs, list):
            rec["n_substeps"] = len(subs)
            rec["substep_ok"] = [bool(s.get("ok")) for s in subs if isinstance(s, dict)]
            rec["stopped"] = obj.get("stopped")
        out.append(rec)
        pending_msg = None
        step += 1
    return out


if __name__ == "__main__":
    import glob, sys
    d = sys.argv[1] if len(sys.argv) > 1 else "data/raw/traces"
    files = sorted(glob.glob(os.path.join(d, "*.jsonl.gz")))
    tot = 0
    for f in files[:5]:
        eid = os.path.basename(f).replace(".jsonl.gz", "")
        recs = parse_trace(f, eid)
        tot += len(recs)
        print(eid, "calls:", len(recs))
    print("total in first 5:", tot)
