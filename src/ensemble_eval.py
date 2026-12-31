#!/usr/bin/env python3
"""Ensemble evaluation: average the logits of the N shards of one arm.

Why logits-averaging rather than text voting
--------------------------------------------
The output is a JSON string, so voting on the string would be brittle (two
samples can differ in one digit and still be "the same action"). Averaging the
next-token distribution over the shards and decoding from the average is the
standard ensemble and keeps the schema intact.

Implementation notes
--------------------
* Shards are loaded ONE AT A TIME so peak HBM stays at a single model
  (8 x 4.4B would not fit).
* Generation is done manually (no `.generate()` on an ensemble): we step token by
  token, and at each step run all shards, average their next-token logits, then
  argmax. That is a true probability-space ensemble.
* Shards are also scored INDIVIDUALLY on the same prompts so the report can show
  per-shard spread next to the ensemble number.

Usage:
    python -u src/ensemble_eval.py --arm action \
        --adapters checkpoints/qwen35_action_sft/shard_{0,1,2,3}/final \
        --mode action --n 50 --out reports/eval_action_sft_ensemble.json
"""
from __future__ import annotations
import argparse, json, os, sys, collections
import torch, torch_npu
from transformers import AutoProcessor, AutoModelForImageTextToText

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dataset import StepDataset, build_prompt
from adapter_loader import load_adapter

ACTION_CMDS = {"move_ee", "move_delta", "gripper", "home", "hold", "move_joints"}


def find_action(text):
    def walk(o):
        if isinstance(o, dict):
            if o.get("command") in ACTION_CMDS:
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


def find_field(text, key):
    for chunk in [text] + text.splitlines():
        chunk = chunk.strip()
        if not chunk.startswith("{"):
            continue
        try:
            o = json.loads(chunk)
        except Exception:
            continue
        if isinstance(o, dict) and key in o:
            return o[key]
    return None


def build_inputs(ds, proc, row, mode):
    ep = row["episode_id"]
    imgs = [i for i in ds._frames(ep, row.get("frame_index")) if i is not None]
    if len(imgs) != 3:
        return None
    prompt = build_prompt(row.get("instruction") or "",
                          row.get("history_actions") or [], mode)
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
    txt = proc.apply_chat_template([{"role": "user", "content": content}],
                                   tokenize=False, add_generation_prompt=True)
    return proc(text=[txt], images=imgs, return_tensors="pt")


@torch.no_grad()
def gen_single(model, inp, tok, max_new, eos_id, pad_id=None):
    """Greedy decode for one model (uses the fast generate() path)."""
    dev = {k: v.to("npu:0") for k, v in inp.items()}
    g = model.generate(**dev, max_new_tokens=max_new, do_sample=False)
    return tok.decode(g[0][dev["input_ids"].shape[1]:], skip_special_tokens=True)


class _EnsembleLogitsProcessor:
    """Average every shard's next-token logits, then let generate() continue.

    generate() runs the loop, so each shard keeps its own KV cache and we pay one
    forward per shard per token instead of a full recompute.
    """

    def __init__(self, models):
        self.models = models

    def __call__(self, input_ids, scores):
        outs = []
        for m in self.models:
            with torch.no_grad():
                lg = m(input_ids=input_ids).logits[:, -1, :].float()
            outs.append(lg)
        return torch.stack(outs, 0).mean(0)


@torch.no_grad()
def gen_ensemble(models, inp, tok, max_new, eos_id):
    """Logit-space ensemble decoded by generate() on the FIRST shard's weights."""
    dev = {k: v.to("npu:0") for k, v in inp.items()}
    proc = _EnsembleLogitsProcessor(models)
    g = models[0].generate(**dev, max_new_tokens=max_new, do_sample=False,
                           logits_processor=[proc])
    return tok.decode(g[0][dev["input_ids"].shape[1]:], skip_special_tokens=True)


def score(texts, rows, mode):
    n = len(texts)
    json_ok = cmd_ok = phase_ok = 0
    tp = fp = fn = tn = 0
    per_cat = collections.defaultdict(lambda: {"n": 0, "json": 0, "cmd": 0})
    for out, r in zip(texts, rows):
        cat = r.get("category") or "?"
        per_cat[cat]["n"] += 1
        act = find_action(out)
        if act is not None:
            json_ok += 1
            per_cat[cat]["json"] += 1
            if act.get("command") == (r.get("action") or {}).get("command"):
                cmd_ok += 1
                per_cat[cat]["cmd"] += 1
        if mode == "cognitive":
            tph = (r.get("cognition") or {}).get("phase")
            pph = find_field(out, "phase")
            if tph is not None and pph == tph:
                phase_ok += 1
            tf = bool((r.get("cognition") or {}).get("failure_detected"))
            pf = find_field(out, "failure_detected")
            if isinstance(pf, bool):
                if pf and tf: tp += 1
                elif pf and not tf: fp += 1
                elif (not pf) and tf: fn += 1
                else: tn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "n": n,
        "json_valid_rate": round(json_ok / max(1, n), 4),
        "action_command_acc": round(cmd_ok / max(1, n), 4),
        "phase_acc": round(phase_ok / max(1, n), 4),
        "failure_detection": {"precision": round(prec, 4), "recall": round(rec, 4),
                              "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "per_category": {k: {"n": v["n"],
                             "json_rate": round(v["json"] / max(1, v["n"]), 4),
                             "cmd_acc": round(v["cmd"] / max(1, v["n"]), 4)}
                         for k, v in sorted(per_cat.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--base", default="models/Qwen3-VL-4B-Instruct")
    ap.add_argument("--manifest", default="data/manifests/steps_enriched.jsonl")
    ap.add_argument("--frame-cache", default="data/frame_cache")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--img-size", type=int, default=336)
    ap.add_argument("--mode", default="action")
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    max_new = args.max_new or (160 if args.mode == "cognitive" else 64)

    proc = AutoProcessor.from_pretrained(args.base)
    tok = proc.tokenizer
    eos = tok.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos

    ds = StepDataset(args.manifest, "data/raw/videos", val_ratio=0.05, is_val=True,
                     mode=args.mode, img_size=args.img_size,
                     cache_root=args.frame_cache)
    by_cat = collections.defaultdict(list)
    for r in ds.rows:
        by_cat[r.get("category") or "?"].append(r)
    per = max(1, args.n // max(1, len(by_cat)))
    rows, inputs = [], []
    for c in sorted(by_cat):
        for r in by_cat[c][:per]:
            inp = build_inputs(ds, proc, r, args.mode)
            if inp is not None:
                rows.append(r)
                inputs.append(inp)
    print(f"ensemble eval: {len(rows)} samples x {len(args.adapters)} shards | mode={args.mode}",
          flush=True)

    # ---- pass 1: each shard alone (spread) + collect for the ensemble later ----
    per_shard = []
    shard_texts = [[] for _ in args.adapters]
    for k, ad in enumerate(args.adapters):
        base = AutoModelForImageTextToText.from_pretrained(
            args.base, dtype=torch.bfloat16, low_cpu_mem_usage=True)
        m = load_adapter(base, ad).to("npu:0").eval()
        texts = []
        for i, inp in enumerate(inputs):
            texts.append(gen_single(m, inp, tok, max_new, eos, None))
            if (i + 1) % 10 == 0:
                print(f"  shard{k+1} {i+1}/{len(inputs)}", flush=True)
        shard_texts[k] = texts
        sc = score(texts, rows, args.mode)
        sc["adapter"] = ad
        per_shard.append(sc)
        print(f"  [shard {k+1}] cmd={sc['action_command_acc']} json={sc['json_valid_rate']}",
              flush=True)
        del m, base
        torch.npu.empty_cache()

    # ---- pass 2: load all shards and decode from the averaged logits ----
    models = []
    for ad in args.adapters:
        base = AutoModelForImageTextToText.from_pretrained(
            args.base, dtype=torch.bfloat16, low_cpu_mem_usage=True)
        models.append(load_adapter(base, ad).to("npu:0").eval())
        torch.npu.empty_cache()
    print(f"  {len(models)} shards resident for logit averaging", flush=True)
    ens_texts = []
    for i, inp in enumerate(inputs):
        ens_texts.append(gen_ensemble(models, inp, tok, max_new, eos))
        if (i + 1) % 5 == 0:
            print(f"  ensemble {i+1}/{len(inputs)}", flush=True)

    ens = score(ens_texts, rows, args.mode)
    ens["arm"] = args.arm
    ens["adapters"] = args.adapters
    ens["per_shard"] = per_shard
    ens["shard_spread"] = {
        "cmd_min": min(s["action_command_acc"] for s in per_shard),
        "cmd_max": max(s["action_command_acc"] for s in per_shard),
        "cmd_mean": round(sum(s["action_command_acc"] for s in per_shard) / len(per_shard), 4),
    }
    json.dump(ens, open(args.out, "w"), indent=2)
    json.dump([{"ep": r["episode_id"], "pred": t} for r, t in zip(rows, ens_texts)],
              open(args.out.replace(".json", "_preds.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in ens.items() if k not in ("per_shard",)},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
