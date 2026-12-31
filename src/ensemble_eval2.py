#!/usr/bin/env python3
"""True logit-space ensemble over the shards of one arm.

Two previous attempts failed and are documented here so the fix is auditable:

  attempt 1 - hand-rolled decode that called model(input_ids=...) WITHOUT images.
              The logits therefore came from a text-only path that does not match
              training, and the number would have been meaningless.
  attempt 2 - logits_processor + generate(): the processor only receives
              `input_ids`, so images were again missing, and it also re-ran the
              whole sequence per token.

The working approach, verified by scripts/test_kvcache.py against generate()
(token-exact):
  * prefill each shard ONCE with the multimodal prompt (images included),
  * keep its past_key_values,
  * at every step run a single-token forward per shard, average the next-token
    logits, argmax, then feed that token to all shards.

Cost is one forward per shard per token instead of a full recompute, and the
cache_position is advanced properly so the multimodal rope stays aligned.

Usage:
    python -u src/ensemble_eval2.py --arm action \
        --adapters checkpoints/qwen35_action_sft/shard_{0,1,2,3}/final \
        --mode action --n 50 --out reports/eval_action_ensemble.json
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


@torch.no_grad()
def decode_ensemble(models, dev, tok, max_new, eos_id):
    """Prefill every shard, then average per-token logits over the shards."""
    # ---- prefill: each shard sees the SAME multimodal input ----
    pasts, logits_list = [], []
    for m in models:
        o = m(**dev, use_cache=True)
        pasts.append(o.past_key_values)
        logits_list.append(o.logits[:, -1, :].float())

    ids = dev["input_ids"]
    attn = dev["attention_mask"]
    prompt_len = ids.shape[1]
    out_tokens = []

    for step in range(max_new):
        avg = torch.stack(logits_list, 0).mean(0)
        nxt = avg.argmax(-1, keepdim=True)
        out_tokens.append(int(nxt))
        if int(nxt) == eos_id:
            break
        ids = torch.cat([ids, nxt], dim=1)
        attn = torch.cat([attn, torch.ones((1, 1), dtype=attn.dtype,
                                           device=attn.device)], dim=1)
        cur_pos = torch.tensor([prompt_len + step], device=ids.device)
        logits_list = []
        for k, m in enumerate(models):
            o = m(input_ids=ids[:, -1:], past_key_values=pasts[k], use_cache=True,
                  attention_mask=attn, cache_position=cur_pos)
            pasts[k] = o.past_key_values
            logits_list.append(o.logits[:, -1, :].float())

    return tok.decode(torch.tensor(out_tokens), skip_special_tokens=True)


@torch.no_grad()
def decode_single(m, dev, tok, max_new):
    g = m.generate(**dev, max_new_tokens=max_new, do_sample=False)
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
            if find_field(out, "phase") == tph and tph is not None:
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
    ap.add_argument("--frame-cache", default="data/frame_cache")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--img-size", type=int, default=336)
    ap.add_argument("--mode", default="action")
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--skip-single", action="store_true",
                    help="skip the per-shard pass (already measured separately)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    max_new = args.max_new or (160 if args.mode == "cognitive" else 64)

    proc = AutoProcessor.from_pretrained(args.base)
    tok = proc.tokenizer
    eos = tok.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos

    ds = StepDataset("data/manifests/steps_enriched.jsonl", "data/raw/videos",
                     val_ratio=0.0, is_val=False, mode=args.mode,
                     img_size=args.img_size, cache_root=args.frame_cache,
                     split_partition=["B"])
    by_cat = collections.defaultdict(list)
    for r in ds.rows:
        by_cat[r.get("category") or "?"].append(r)
    per = max(1, args.n // max(1, len(by_cat)))

    rows, devs = [], []
    for c in sorted(by_cat):
        for r in by_cat[c][:per]:
            imgs = [i for i in ds._frames(r["episode_id"], r.get("frame_index"))
                    if i is not None]
            if len(imgs) != 3:
                continue
            prompt = build_prompt(r.get("instruction") or "",
                                  r.get("history_actions") or [], args.mode)
            content = [{"type": "image"} for _ in imgs] + \
                      [{"type": "text", "text": prompt}]
            txt = proc.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True)
            enc = proc(text=[txt], images=imgs, return_tensors="pt")
            rows.append(r)
            devs.append({k: v.to("npu:0") for k, v in enc.items()})
    print(f"ensemble: {len(rows)} samples x {len(args.adapters)} shards | mode={args.mode}",
          flush=True)

    # ---- optional per-shard baseline on the same prompts ----
    per_shard = []
    if not args.skip_single:
        for k, ad in enumerate(args.adapters):
            base = AutoModelForImageTextToText.from_pretrained(
                args.base, dtype=torch.bfloat16, low_cpu_mem_usage=True)
            m = load_adapter(base, ad).to("npu:0").eval()
            texts = [decode_single(m, d, tok, max_new) for d in devs]
            sc = score(texts, rows, args.mode)
            sc["adapter"] = ad
            per_shard.append(sc)
            print(f"  [shard {k+1}] cmd={sc['action_command_acc']} json={sc['json_valid_rate']}",
                  flush=True)
            del m, base
            torch.npu.empty_cache()

    # ---- load all shards, decode from the averaged logits ----
    models = []
    for ad in args.adapters:
        base = AutoModelForImageTextToText.from_pretrained(
            args.base, dtype=torch.bfloat16, low_cpu_mem_usage=True)
        models.append(load_adapter(base, ad).to("npu:0").eval())
        torch.npu.empty_cache()
    print(f"  {len(models)} shards resident", flush=True)

    ens_texts = []
    for i, d in enumerate(devs):
        ens_texts.append(decode_ensemble(models, d, tok, max_new, eos))
        if (i + 1) % 5 == 0:
            print(f"  ensemble {i+1}/{len(devs)}", flush=True)

    ens = score(ens_texts, rows, args.mode)
    ens["arm"] = args.arm
    ens["adapters"] = args.adapters
    ens["per_shard"] = per_shard
    if per_shard:
        cmds = [s["action_command_acc"] for s in per_shard]
        ens["shard_spread"] = {"min": min(cmds), "max": max(cmds),
                               "mean": round(sum(cmds) / len(cmds), 4)}
    json.dump(ens, open(args.out, "w"), indent=2)
    json.dump([{"episode_id": r["episode_id"], "category": r.get("category"),
                "pred": t, "truth_command": (r.get("action") or {}).get("command")}
               for r, t in zip(rows, ens_texts)],
              open(args.out.replace(".json", "_preds.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in ens.items() if k not in ("per_shard",)},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
