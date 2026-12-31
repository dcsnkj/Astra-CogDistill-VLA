"""agent_trace_parser_v2 — event-faithful parser for astra_control codex traces.

Reconstructs the REAL rollout stream of the teacher (gpt-6-astra via codex, MCP
server `astra_control`) exactly in event order, without inventing anything:

  event kinds produced:
    launch        (from the release table; not in the raw stream)
    message       agent_message item.completed  -> assistant text turn
    tool_call     mcp_tool_call item, with:
                    - arguments            verbatim (never truncated)
                    - result_texts         every text block verbatim
                    - image_keys           `<image KEY>` view keys in order
                    - request_status       completed | tool_error | no_result
    error         stream/harness error (context only, never a target)

No continuous-action recovery, no sub-action extraction, no label invention.
The parsed receipt (JSON the tool returned) is kept verbatim + classified.
"""
from __future__ import annotations
import gzip, json
from typing import Any


def load_events(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _image_keys(res: dict | None) -> list[str]:
    out = []
    for p in (res or {}).get("content") or []:
        if isinstance(p, dict) and p.get("type") == "image":
            d = p.get("data") or ""
            if d.startswith("<image ") and d.endswith(">"):
                out.append(d[7:-1])
            else:
                out.append("UNKNOWN_IMAGE_KEY")
    return out


def _args_json(rec: dict) -> None:
    """Normalise `arguments` (dict, JSON string, or other) into rec in place."""
    a = rec.get("arguments")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except Exception:
            a = None
        rec["arguments"] = a
    if isinstance(a, dict):
        rec["arguments_json"] = json.dumps(a, ensure_ascii=False, sort_keys=True)
        rec["args_valid"] = True
    else:
        rec["arguments_json"] = None
        rec["args_valid"] = False


def _result_texts(res: dict | None) -> list[str]:
    return [p.get("text", "") for p in (res or {}).get("content") or []
            if isinstance(p, dict) and p.get("type") == "text"]


def parse_stream(path: str) -> dict:
    """Return {'events': [...], 'stats': {...}} in original stream order."""
    rows = load_events(path)
    events: list[dict] = []
    open_calls: dict[str, dict] = {}
    stats = {"stream_error": 0, "turn_failed": 0, "item_error": 0,
             "messages": 0, "calls_started": 0, "calls_completed": 0,
             "calls_no_result": 0, "calls_tool_error": 0}

    for r in rows:
        t = r.get("type")
        if t in ("thread.started", "turn.started"):
            continue
        if t == "error":
            stats["stream_error"] += 1
            events.append({"kind": "error", "text": str(r.get("message") or r)[:500]})
            continue
        if t == "turn.failed":
            stats["turn_failed"] += 1
            events.append({"kind": "turn_failed", "text": str(r.get("message") or r)[:500]})
            continue
        if t not in ("item.started", "item.completed"):
            continue
        it = r.get("item") or {}
        iid = it.get("id") or ""
        k = it.get("type")

        if k == "agent_message" and t == "item.completed":
            stats["messages"] += 1
            events.append({"kind": "message", "item_id": iid,
                           "text": it.get("text") or ""})
            continue

        if k == "error":
            stats["item_error"] += 1
            events.append({"kind": "error", "item_id": iid,
                           "text": str(it.get("text") or it.get("message") or "")[:500]})
            continue

        if k == "mcp_tool_call":
            if t == "item.started":
                stats["calls_started"] += 1
                rec = {"kind": "tool_call", "item_id": iid, "tool": it.get("tool") or "",
                       "server": it.get("server") or "",
                       "arguments": it.get("arguments"),
                       "arguments_json": None, "args_valid": None,
                       "result_texts": [], "image_keys": [],
                       "request_status": "issued",
                       "error": None, "receipt": None, "ok": None}
                _args_json(rec)
                # separate dict for the completion: the issued record must stay
                # immutable or downstream order checks break
                open_calls[iid] = rec
                events.append(rec)
                continue
            # item.completed -> its OWN event (never mutate the issued one)
            start_rec = open_calls.pop(iid, None)
            rec = {"kind": "tool_call", "item_id": iid, "tool": it.get("tool") or "",
                   "server": it.get("server") or "",
                   "arguments": it.get("arguments"),
                   "arguments_json": None, "args_valid": None,
                   "result_texts": [], "image_keys": [],
                   "request_status": "no_result",
                   "error": None, "receipt": None, "ok": None}
            _args_json(rec)
            if not rec["args_valid"] and start_rec is not None and start_rec["args_valid"]:
                rec["arguments"] = start_rec["arguments"]
                rec["arguments_json"] = start_rec["arguments_json"]
                rec["args_valid"] = True
            res = it.get("result")
            err = it.get("error")
            rec["result_texts"] = _result_texts(res)
            rec["image_keys"] = _image_keys(res)
            if err:
                rec["request_status"] = "tool_error"
                rec["error"] = str(err)[:500]
                stats["calls_tool_error"] += 1
            elif res is None:
                rec["request_status"] = "no_result"
                stats["calls_no_result"] += 1
            else:
                rec["request_status"] = "completed"
                rec["receipt"] = parse_receipt(rec["tool"], rec["result_texts"])
                rec["ok"] = rec["receipt"]["ok"] if rec["receipt"] else None
                stats["calls_completed"] += 1
            events.append(rec)
            continue
        # other item types (reasoning/web_search would appear here) - keep as context
        events.append({"kind": "other_item", "item_id": iid, "type": k})

    # calls still open at stream end keep request_status="no_result" (ok=None),
    # matching the release table's ok=null convention.
    return {"events": events, "stats": stats}


REQUIRED_ARGS = {
    "goal": set(),
    "observe": set(),
    "measure": {"observation_id", "queries"},
    "step": {"action_id", "observation_id", "actions"},
    "run": {"observation_id", "steps"},
    "action_status": {"action_id"},
    "assess": {"observation_id", "outcome", "evidence"},
}


def args_complete(tool: str, arguments: dict | None) -> tuple[bool, list[str]]:
    if not isinstance(arguments, dict):
        return False, ["arguments_not_object"]
    missing = [k for k in REQUIRED_ARGS.get(tool, set()) if k not in arguments]
    return (len(missing) == 0), missing


def parse_receipt(tool: str, texts: list[str]) -> dict | None:
    """Parse the compact JSON receipt (first text block) the tool returned.

    Some results arrive double-wrapped: content[0].text is itself a JSON object
    whose own `content[0].text` holds the receipt. Unwrap such layers (provenance
    is kept in `unwrapped_layers`). Three-state ok: True / False / None(unknown).
    """
    if not texts:
        return None
    raw = texts[0]
    layers = 0
    obj = None
    cur = raw
    for _ in range(4):
        try:
            obj = json.loads(cur)
        except Exception:
            obj = None
            break
        if isinstance(obj, dict) and isinstance(obj.get("content"), list) \
                and obj["content"] and isinstance(obj["content"][0], dict) \
                and "text" in obj["content"][0]:
            cur = obj["content"][0]["text"]
            layers += 1
            continue
        break
    if obj is None or not isinstance(obj, dict):
        return {"parse_ok": False, "ok": None, "raw_head": raw[:400]}
    rc = {"parse_ok": True}
    if layers:
        rc["unwrapped_layers"] = layers
    rc["ok"] = obj["ok"] if "ok" in obj else None          # True/False/None
    for k in ("observation_id", "done", "stopped", "labels", "seconds", "budget"):
        if k in obj:
            rc[k] = obj[k]
    if rc.get("observation_id") is None and isinstance(obj.get("obs"), dict):
        rc["observation_id"] = obj["obs"].get("observation_id")
    if isinstance(obj.get("steps"), list):
        rc["substeps"] = [
            {kk: s.get(kk) for kk in ("k", "ok", "action_id", "status", "arms", "samples")
             if kk in s} if isinstance(s, dict) else {"raw": s}
            for s in obj["steps"]]
    if isinstance(obj.get("points"), list):
        rc["points"] = obj["points"]
    if isinstance(obj.get("obs"), dict):
        rc["obs"] = obj["obs"]
    if "error" in obj and obj["error"] is not None:
        rc["error"] = obj["error"]
    return rc


def failure_evidence(receipt: dict | None, error: str | None) -> dict:
    """Classify what the receipt ACTUALLY reported. Never guesses."""
    ev = {"request_error": bool(error),
          "ok_false": False, "substep_false": False, "stopped": False,
          "unknown": False, "quote": None}
    if error:
        ev["quote"] = str(error)[:300]
        return ev
    if receipt is None:
        ev["unknown"] = True
        return ev
    if not receipt.get("parse_ok", True):
        ev["unknown"] = True
        ev["quote"] = (receipt.get("raw_head") or "")[:300]
        return ev
    if receipt.get("ok") is False:
        ev["ok_false"] = True
        ev["quote"] = json.dumps({k: receipt[k] for k in ("error", "stopped") if k in receipt},
                                 ensure_ascii=False)[:300] or None
    subs = receipt.get("substeps") or []
    if any(isinstance(s, dict) and s.get("ok") is False for s in subs):
        ev["substep_false"] = True
        bad = [s for s in subs if isinstance(s, dict) and s.get("ok") is False][0]
        ev["quote"] = json.dumps(bad, ensure_ascii=False)[:300]
    if receipt.get("stopped"):
        ev["stopped"] = True
        ev["quote"] = json.dumps(receipt.get("stopped"), ensure_ascii=False)[:300]
    if receipt.get("ok") is None and not ev["ok_false"] and not ev["substep_false"]:
        ev["unknown"] = True
    return ev


if __name__ == "__main__":
    import sys
    d = parse_stream(sys.argv[1])
    print("stats:", d["stats"])
    for e in d["events"][:8]:
        print(e.get("kind"), e.get("tool") or "", e.get("request_status") or "",
              len(e.get("image_keys") or []))
