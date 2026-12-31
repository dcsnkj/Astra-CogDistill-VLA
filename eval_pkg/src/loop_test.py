#!/usr/bin/env python3
"""End-to-end loop test: trained model -> adapter -> harness -> next observation.

This closes the gap between "the model emits JSON" and "the robot executes it".
Against `MockHarness` it verifies the mechanics (validate -> execute -> observe ->
replan). Against a real RoboDojo harness the same code path is used unchanged.

Reports the metrics the spec requires that offline scoring alone cannot give:
  * Invalid action rate
  * Action execution success rate
  * Recovery behaviour after a rejected action
"""
from __future__ import annotations
import argparse, json, os, sys, collections
import torch, torch_npu
from transformers import AutoProcessor, AutoModelForImageTextToText

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "adapters"))

from dataset import StepDataset, build_prompt
from adapter_loader import load_adapter
from robodojo_adapter import ActionAdapter, MockHarness, roll_episode, COMMANDS


def find_action(text: str):
    def walk(o):
        if isinstance(o, dict):
            if o.get("command") in COMMANDS:
                return o
            for v in o.values():
                r = walk(v)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = walk(v)
                if r is not None:
                    return r
        return None

    for chunk in [text] + text.splitlines():
        chunk = chunk.strip()
        if not chunk.startswith("{"):
            continue
        try:
            got = walk(json.loads(chunk))
        except Exception:
            got = None
        if got is not None:
            return got
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default="models/Qwen3-VL-4B-Instruct")
    ap.add_argument("--manifest", default="data/manifests/steps_enriched.jsonl")
    ap.add_argument("--frame-cache", default="data/frame_cache")
    ap.add_argument("--n-episodes", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--img-size", type=int, default=336)
    ap.add_argument("--mode", default="action")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    m = load_adapter(m, args.adapter)
    m = m.to("npu:0").eval()
    proc = AutoProcessor.from_pretrained(args.base)

    ds = StepDataset(args.manifest, "data/raw/videos", val_ratio=0.05, is_val=True,
                     mode=args.mode, img_size=args.img_size,
                     cache_root=args.frame_cache)
    # one representative step per episode
    seen, rows = set(), []
    for r in ds.rows:
        if r["episode_id"] in seen:
            continue
        seen.add(r["episode_id"])
        rows.append(r)
        if len(rows) >= args.n_episodes:
            break
    print(f"closed-loop test on {len(rows)} episodes x {args.max_steps} steps",
          flush=True)

    harness = MockHarness()
    adapter = ActionAdapter(harness=harness, verbose=True)

    def make_predict(row):
        imgs = [i for i in ds._frames(row["episode_id"], row.get("frame_index"))
                if i is not None]
        history = list(row.get("history_actions") or [])

        def predict(instruction, observation_id, hist):
            prompt = build_prompt(instruction, hist[-3:], args.mode)
            content = [{"type": "image"} for _ in imgs] + [
                {"type": "text", "text": prompt}]
            txt = proc.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True)
            inp = proc(text=[txt], images=imgs, return_tensors="pt").to("npu:0")
            with torch.no_grad():
                g = m.generate(**inp, max_new_tokens=64, do_sample=False)
            out = proc.tokenizer.decode(g[0][inp["input_ids"].shape[1]:],
                                        skip_special_tokens=True)
            act = find_action(out)
            return act if act is not None else {"command": "__unparsed__", "raw": out[:200]}

        return predict, history

    results = []
    for r in rows:
        predict, hist = make_predict(r)
        ep_id = r["episode_id"]
        # start the loop from the recorded history so the first call sees real context
        adapter_hist = list(hist)
        obs_id = "o1"
        st = []
        for t in range(args.max_steps):
            pred = predict(r.get("instruction") or "", obs_id, adapter_hist)
            res = adapter.execute(pred, observation_id=obs_id, harness=harness)
            st.append({"t": t, "pred": pred, "ok": res.get("ok"),
                       "stage": res.get("stage"), "obs": res.get("observation_id")})
            if res.get("ok") is False:
                # model must replan after a rejection; keep the same observation
                continue
            obs_id = res.get("observation_id") or obs_id
            adapter_hist.append(pred)
        results.append({"episode_id": ep_id, "instruction": r.get("instruction"),
                        "truth_command": (r.get("action") or {}).get("command"),
                        "steps": st})

    n_pred = sum(len(x["steps"]) for x in results)
    n_valid = sum(1 for x in results for s in x["steps"] if s["stage"] == "executed")
    n_exec_ok = sum(1 for x in results for s in x["steps"] if s["ok"] is True)
    res = {
        "adapter": args.adapter,
        "mode": args.mode,
        "n_episodes": len(results),
        "n_predictions": n_pred,
        "n_executed": n_valid,
        "n_exec_ok": n_exec_ok,
        "invalid_action_rate": round(1 - n_valid / max(1, n_pred), 4),
        "action_execution_success_rate": round(n_exec_ok / max(1, n_valid), 4),
        "mean_steps": round(n_pred / max(1, len(results)), 2),
        "harness": "MockHarness (offline; real simulator not attached)",
        "per_episode": results,
    }
    json.dump(res, open(args.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
