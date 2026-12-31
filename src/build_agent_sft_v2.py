"""build_agent_sft_v2 — rebuild Part A as multi-turn agent SFT data.

Faithful to the real rollout:  the teacher (gpt-6-astra via codex) saw
observations that were either the launch images or the images returned inside a
completed tool result, and it answered with public messages and MCP tool calls
(astra_control: observe/measure/run/step/action_status/assess).  Everything in
this builder comes from those events; nothing is synthesised.

Turn model (matches codex's sequential MCP loop):
  a turn is one assistant decision moment:
      observation   = images of the most recent completed tool result BEFORE
                      this moment (or the launch images at episode start)
      context       = every earlier assistant output + tool result (refs)
      assistant_output = the message(s) and/or tool_call(s) issued at this
                      moment, verbatim, before the next result arrives
      tool_execution = the result(s) that arrived for THIS turn's call(s)

Tiers (per turn):
  tier1  multimodal: every observation image resolves in views/ metadata
  tier2  text/tool-use: no verifiable image for this decision (receipts intact)
  tier3  weak: receipt unknown (ok=null / unparsable) or args incomplete,
         kept as context/history but NOT a strong-supervision target
  excluded: unusable (bad args, empty output, identity failure)

Hard isolation: only split=='A' episodes are read from the release table.
"""
from __future__ import annotations
import argparse, collections, glob, gzip, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_trace_parser_v2 import parse_stream, args_complete, failure_evidence

AAP = "/path/to/workspace/agent_fastwam_recovery_6h/data_probe/aap/shards"
SPL = "/path/to/workspace/agent_fastwam_recovery_6h/splits/robodojo_split.parquet"
TRACES = "/path/to/workspace/Astra-CogDistill-VLA/data/raw/traces"
VIEWS_META = "/path/to/workspace/Astra-CogDistill-VLA/data/raw/views/metadata.csv"
OUT = "/path/to/workspace/Astra-CogDistill-VLA/data/agent_sft_v2_A"


def load_views_keys() -> set:
    keys = set()
    with open(VIEWS_META, newline="", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split(",")
        ki = header.index("key")
        for line in fh:
            keys.add(line.split(",")[ki])
    return keys


def as_list(x):
    if x is None:
        return []
    try:
        return list(x)
    except TypeError:
        return []


def build_episode(eid: str, meta: dict, trace_path: str, views_keys: set,
                  split_role: str) -> dict:
    """Return {episode_record, turn_records, excluded_records}."""
    stream = parse_stream(trace_path)
    ev = stream["events"]

    ep = {
        "episode_id": eid, "split": "A", "split_role": split_role,
        "task": meta.get("task"), "category": meta.get("category"),
        "outcome": meta.get("outcome"),
        "score": float(meta.get("score") or 0),
        "instruction": meta.get("instruction"),
        "prompt_text_sha8": None,
        "model": meta.get("model"), "backend": meta.get("backend"),
        "effort": meta.get("effort"),
        "official": meta.get("official"),
        "timing": meta.get("timing"),
        "stream_stats": stream["stats"],
        "n_turns": 0, "n_excluded": 0,
        "tier_counts": {}, "provenance": {
            "trace": os.path.relpath(trace_path, "/mnt/sfs-turbo-wangfei/liwenhao"),
            "release_table": "aap/shards (Agent-as-Policy/agent-as-policy-robodojo)",
        },
    }
    pt = meta.get("prompt_text")
    if isinstance(pt, str) and pt:
        import hashlib
        ep["prompt_text_sha8"] = hashlib.sha256(pt.encode("utf-8")).hexdigest()[:8]

    # launch observation from the official table (step 0 kind=launch)
    launch_keys: list[str] = []
    for el in as_list(meta.get("traces")):
        if el.get("kind") == "launch":
            launch_keys = [str(k) for k in as_list(el.get("image_keys"))]
            break
    launch_missing = [k for k in launch_keys if k not in views_keys]

    turns: list[dict] = []
    excluded: list[dict] = []
    cur_obs = {
        "images": [{"view_key": k, "resolvable": k in views_keys} for k in launch_keys],
        "observation_source": "launch",
        "observation_item_id": None,
        "visual_available": len(launch_keys) > 0,
        "visual_alignment": "verified" if (launch_keys and not launch_missing)
                            else ("missing" if launch_keys else "none"),
        "missing_views": launch_missing,
        "frame_alignment_evidence":
            "launch images: release-table traces[0].image_keys, keys resolve in views/metadata.csv"
            if not launch_missing else
            "launch images: %d of %d keys NOT resolvable in views metadata" % (len(launch_missing), len(launch_keys)),
        "observation_id_hint": "o1",
        "visible_state": None,
    }

    # ---- walk the stream, group assistant outputs until a result arrives ----
    pending_msgs: list[str] = []
    pending_calls: list[dict] = []

    def flush(arrived_results: list[dict], ended: bool):
        """Materialise ONE turn from the pending buffer."""
        nonlocal cur_obs
        assistant_text = "\n".join(m for m in pending_msgs if m and m.strip()) or None
        calls = [c for c in pending_calls]
        if not calls and not assistant_text:
            return
        t = {
            "turn_id": len(turns),
            "observation": cur_obs,
            "assistant_output": {
                "text": assistant_text,
                "tool_calls": [{
                    "name": c["tool"],
                    "arguments": c["arguments"] if c["args_valid"] else None,
                    "arguments_json": c["arguments_json"],
                    "item_id": c["item_id"],
                    "args_complete": args_complete(c["tool"], c["arguments"])[0]
                        if c["args_valid"] else False,
                } for c in calls],
            },
            "tool_execution": None,
            "quality": {},
        }
        # ---- tool execution for this turn's calls (the results that arrived) ----
        results = []
        te = None
        if arrived_results:
            for c, r in zip(calls, arrived_results):
                complete = args_complete(c["tool"], c["arguments"] if c["args_valid"] else None)
                fev = failure_evidence(r.get("receipt"), r.get("error"))
                results.append({
                    "item_id": r["item_id"],
                    "request_status": r["request_status"],
                    "result_texts": r["result_texts"],
                    "image_keys": r["image_keys"],
                    "receipt": r["receipt"],
                    "failure_evidence": fev,
                    "args_complete": complete[0],
                    "args_missing": complete[1],
                })
            te = {
                "raw_results": results,
                "request_status": results[0]["request_status"],
                "ok_states": [r["receipt"]["ok"] if r["receipt"] else None for r in results],
                "substep_status": [
                    (r["receipt"].get("substeps") if r["receipt"] else None) for r in results],
                "returned_images": [
                    {"view_key": k, "resolvable": k in views_keys}
                    for r in results for k in r["image_keys"]],
            }
        t["tool_execution"] = te

        # ---- quality / tier ----
        flags = []
        comps = [args_complete(c["tool"], c["arguments"] if c["args_valid"] else None)
                 for c in calls]
        if calls and any(not c["args_valid"] for c in calls):
            flags.append("arguments_invalid")
            tier = "excluded"; reason = "tool call arguments are not a JSON object"
        elif calls and all(not ok for ok, _miss in comps):
            flags.append("args_required_missing")
            tier = "excluded"
            reason = "tool call missing required arguments: " + \
                ",".join(comps[0][1])
        elif not assistant_text and not calls:
            tier = "excluded"; reason = "empty assistant output"
        else:
            # receipt supervision state
            if calls and te is None:
                # call issued but the episode ended before any result arrived
                flags.append("receipt_unknown")
            elif te is not None and any(
                    r["receipt"] is None or r["receipt"].get("ok") is None
                    for r in results):
                flags.append("receipt_unknown")
            missing_imgs = list(cur_obs.get("missing_views") or [])
            if missing_imgs:
                flags.append("observation_key_unresolved")
            vis = cur_obs.get("visual_available")
            if vis and not missing_imgs:
                tier = "tier1"
            elif vis and missing_imgs:
                tier = "tier2"
                flags.append("observation_key_unresolved")
            else:
                tier = "tier2"
                flags.append("no_verifiable_image")
            if "receipt_unknown" in flags:
                # weak supervision only: the assistant output itself is real,
                # but the environment response is missing/unknown here
                tier = "tier3" if tier in ("tier1", "tier2") else tier
            reason = None
        t["quality"] = {
            "tier": tier,
            "exclusion_reason": reason,
            "supervision_valid": tier in ("tier1", "tier2"),
            "visual_valid": tier == "tier1",
            "text_valid": bool(assistant_text) or bool(calls),
            "flags": flags,
            "stream_error_adjacent": stream_error_flag[0],
        }
        if tier == "excluded":
            excluded.append({"episode_id": eid, "turn_id": t["turn_id"],
                             "reason": reason, "tier": tier})
        else:
            turns.append(t)
            ep["tier_counts"][tier] = ep["tier_counts"].get(tier, 0) + 1

        # ---- advance the observation ----
        # In the real codex rollout every model call resends the full context
        # (median input 1.45M tokens, 1.40M of them cached), so the images the
        # agent decides on at turn k are the most recent images returned by any
        # earlier tool result. When THIS turn's results carry no new image, that
        # visual context is carried over unchanged -- this is what the teacher
        # actually saw, recorded with its exact provenance and staleness gap.
        if te is not None:
            imgs = [d for r in results for d in te.get("returned_images") or []
                    if r.get("request_status") == "completed"]
            if imgs:
                missing = [k for k in (d["view_key"] for d in imgs)
                           if k not in views_keys]
                first = results[0]["receipt"] or {}
                cur_obs = {
                    "images": imgs,
                    "observation_source": "tool_result",
                    "observation_item_id": results[0]["item_id"],
                    "observation_turn_gap": 0,
                    "visual_available": True,
                    "visual_alignment": "verified" if not missing else "missing",
                    "missing_views": missing,
                    "frame_alignment_evidence":
                        "images returned inside completed tool result %s (the exact payload "
                        "the agent received); keys resolve in views/metadata.csv" % results[0]["item_id"]
                        if not missing else
                        "%d of %d returned image keys NOT resolvable in views metadata" %
                        (len(missing), len(imgs)),
                    "observation_id_hint": first.get("observation_id"),
                    "visible_state": first.get("obs") if isinstance(first.get("obs"), dict) else None,
                    "visible_state_provenance": {
                        "source": "tool_receipt_obs_echo",
                        "item_id": results[0]["item_id"],
                        "available_to_teacher": True,
                        "note": "post-execution observation echoed by the tool; it is the "
                                "input of the NEXT decision, never of this one",
                    } if isinstance(first.get("obs"), dict) else None,
                }
            else:
                # no new image in this result: carry the previous visual context
                prev_imgs = cur_obs.get("images") or []
                gap = (cur_obs.get("observation_turn_gap") or 0) + 1
                src_item = results[0]["item_id"]
                if prev_imgs:
                    missing = [k for k in (d["view_key"] for d in prev_imgs)
                               if k not in views_keys]
                    cur_obs = dict(cur_obs)
                    cur_obs["observation_turn_gap"] = gap
                    cur_obs["visual_alignment"] = "verified" if not missing else "missing"
                    cur_obs["missing_views"] = missing
                    cur_obs["frame_alignment_evidence"] = (
                        "no image in result %s; visual context carried from %s (%d turn(s) old), "
                        "which the codex rollout kept in the model's context window "
                        "(full-context resend, median input 1.45M tokens)"
                        % (src_item, cur_obs.get("observation_item_id"), gap))
                else:
                    cur_obs = dict(cur_obs)
                    cur_obs["observation_turn_gap"] = gap

    stream_error_flag = [False]
    for e in ev:
        k = e.get("kind")
        if k == "error" or k == "turn_failed":
            stream_error_flag[0] = True
            continue
        stream_error_flag[0] = False
        if k == "message":
            pending_msgs.append(e.get("text") or "")
        elif k == "tool_call" and e.get("request_status") == "issued":
            # the call was ISSUED (started); wait for its result
            pending_calls.append(e)
        elif k == "tool_call":
            # a completion arrived for the call(s) issued in this turn
            if pending_calls:
                flush([e], ended=False)
                pending_msgs, pending_calls = [], []
            else:
                # result for a call whose start was never tracked: never silent
                excluded.append({"episode_id": eid, "turn_id": None,
                                 "reason": "orphan tool result without tracked start",
                                 "item_id": e.get("item_id"),
                                 "tool": e.get("tool")})
    # tail: calls still running when the episode ended
    if pending_msgs or pending_calls:
        flush([], ended=True)
        if pending_calls:
            excluded.append({"episode_id": eid, "turn_id": None,
                             "reason": "call still running at episode end (ok=null)",
                             "tools": [c.get("tool") for c in pending_calls]})
    ep["n_turns"] = len(turns)
    ep["n_excluded"] = len(excluded)
    return {"episode": ep, "turns": turns, "excluded": excluded,
            "events": ev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0, help="debug: only N episodes")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import pandas as pd

    print("loading release table (identity columns)...", flush=True)
    cols = ["episode_id", "task", "category", "outcome", "score", "instruction",
            "prompt_text", "traces", "model", "backend", "effort",
            "official", "timing", "tools"]
    df = pd.concat([pd.read_parquet(f, columns=cols)
                    for f in sorted(glob.glob(os.path.join(AAP, "*.parquet")))],
                   ignore_index=True)
    split = pd.read_parquet(SPL)
    smap = dict(zip(split.episode_id, split.split))

    # deterministic episode-level train/val role within A (5%)
    a_ids = sorted(e for e, s in smap.items() if s == "A")
    rnd = random.Random(args.seed)
    shuffled = a_ids[:]
    rnd.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * 0.05))
    val_ids = set(shuffled[:n_val])
    print("A episodes:", len(a_ids), "val:", n_val, flush=True)

    print("loading views metadata keys...", flush=True)
    views_keys = load_views_keys()
    print("views keys:", len(views_keys), flush=True)

    trace_files = {os.path.basename(f)[:-9]: f
                   for f in glob.glob(os.path.join(TRACES, "*.jsonl.gz"))}
    meta_by_id = {r.episode_id: {c: getattr(r, c) for c in cols}
                  for r in df.itertuples()}

    n_done = 0
    global_counts = collections.Counter()
    tool_counts = collections.Counter()
    tool_receipt_counts = collections.Counter()
    ep_f = open(os.path.join(args.out, "episodes.jsonl"), "w", encoding="utf-8")
    turn_f = open(os.path.join(args.out, "turns.jsonl"), "w", encoding="utf-8")
    rec_f = open(os.path.join(args.out, "episode_reconciliation.jsonl"), "w", encoding="utf-8")
    exc_f = open(os.path.join(args.out, "excluded_samples.jsonl"), "w", encoding="utf-8")

    for eid in a_ids:
        meta = meta_by_id.get(eid)
        tp = trace_files.get(eid)
        rec = {"episode_id": eid, "official_split": "A",
               "episode_metadata_exists": meta is not None,
               "trace_exists": tp is not None,
               "split_role": "val" if eid in val_ids else "train"}
        if meta is None or tp is None:
            rec.update({"trace_parse_success": False,
                        "exclusion_reason": "missing metadata or trace",
                        "usable_agent_turns": 0})
            rec_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        try:
            built = build_episode(eid, meta, tp, views_keys,
                                  rec["split_role"])
        except Exception as ex:
            rec.update({"trace_parse_success": False,
                        "exclusion_reason": "build failed: %s" % str(ex)[:200],
                        "usable_agent_turns": 0})
            rec_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            global_counts["build_fail"] += 1
            continue
        ep = built["episode"]
        # episode record: the full linear conversation for traceability
        ep["conversation"] = []
        for e in built["events"]:
            if e.get("kind") in ("message", "tool_call"):
                item = {"kind": e["kind"], "item_id": e.get("item_id")}
                if e["kind"] == "message":
                    item["text"] = e.get("text")
                else:
                    item.update({"tool": e.get("tool"), "arguments": e.get("arguments"),
                                 "arguments_json": e.get("arguments_json"),
                                 "request_status": e.get("request_status"),
                                 "result_texts": e.get("result_texts"),
                                 "image_keys": e.get("image_keys"),
                                 "receipt_ok": e.get("ok")})
                ep["conversation"].append(item)
            elif e.get("kind") in ("error", "turn_failed"):
                ep["conversation"].append({"kind": e["kind"], "text": e.get("text")})
        ep_f.write(json.dumps(ep, ensure_ascii=False) + "\n")
        for t in built["turns"]:
            t["episode_id"] = eid
            turn_f.write(json.dumps(t, ensure_ascii=False) + "\n")
        for x in built["excluded"]:
            x["episode_id"] = eid
            exc_f.write(json.dumps(x, ensure_ascii=False) + "\n")
        rec.update({
            "trace_parse_success": True,
            "tool_call_count": ep["stream_stats"]["calls_started"],
            "agent_message_count": ep["stream_stats"]["messages"],
            "usable_agent_turns": ep["n_turns"],
            "excluded_turns": ep["n_excluded"],
            "tier_counts": ep["tier_counts"],
            "outcome": ep["outcome"], "category": ep["category"],
        })
        rec_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        global_counts["episodes_ok"] += 1
        for k, v in ep["tier_counts"].items():
            global_counts["turn_" + k] += v
        for c in ep["conversation"]:
            if c.get("kind") == "tool_call":
                tool_counts[c["tool"]] += 1
                st = c.get("request_status")
                tool_receipt_counts[(c["tool"], st)] += 1
        n_done += 1
        if n_done % 100 == 0:
            print("episodes", n_done, "turns", sum(v for k, v in global_counts.items()
                                                   if k.startswith("turn_")), flush=True)
        if args.limit and n_done >= args.limit:
            break

    ep_f.close(); turn_f.close(); rec_f.close(); exc_f.close()
    manifest = {
        "version": "agent_sft_v2_A",
        "built_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "source_dataset": {
            "name": "Agent-as-Policy/agent-as-policy-robodojo",
            "revision_sha": json.load(open(os.path.join(
                "/path/to/workspace/Astra-CogDistill-VLA/data/raw",
                "siblings.json"))).get("sha"),
            "aap_shards_dir": AAP,
            "traces_dir": TRACES,
            "views_metadata": VIEWS_META,
        },
        "split_source": SPL,
        "isolation": {
            "train_split": "A", "episodes_in_output": global_counts["episodes_ok"],
            "partB_episodes_in_output": 0,
            "dropped_by_split": ["s0_l003_make_kong", "s0_l008_classify_objects"],
            "val_fraction": 0.05, "val_seed": args.seed,
            "val_is_episode_level": True,
        },
        "rollout_contract": {
            "teacher": "gpt-6-astra via codex (effort=high)",
            "tool_server": "astra_control (MCP)",
            "tools": ["goal", "observe", "measure", "step", "run",
                      "action_status", "assess"],
            "assistant_output": "public agent_message text and/or MCP tool_call arguments",
            "teacher_images": "views/ WebDataset keys referenced by tool result payloads",
        },
        "counts": {
            "episodes": global_counts["episodes_ok"],
            "turns": dict((k[5:], v) for k, v in global_counts.items() if k.startswith("turn_")),
            "excluded_turns": sum(1 for _ in open(os.path.join(args.out, "excluded_samples.jsonl"))),
            "tool_calls": dict(tool_counts),
            "tool_request_status": {"%s/%s" % k: v for k, v in tool_receipt_counts.items()},
        },
        "tier_definitions": {
            "tier1": "multimodal: observation images all resolve in views/ (verified by construction)",
            "tier2": "text/tool-use: no verifiable image at this decision",
            "tier3": "receipt unknown/ok=null kept as context, not strong supervision",
            "excluded": "unusable (invalid args / empty output)",
        },
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print("DONE", json.dumps({k: v for k, v in global_counts.items()},
                             ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
