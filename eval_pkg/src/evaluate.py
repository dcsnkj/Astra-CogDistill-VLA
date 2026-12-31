#!/usr/bin/env python3
"""Offline evaluation on the held-out split (Part B).

Measures everything that can be scored WITHOUT the RoboDojo simulator:
  * action JSON validity / parseability
  * action `command` accuracy vs the teacher
  * phase accuracy
  * failure-detection precision / recall / F1
Broken down per official category so Generalization / Long-Horizon / Memory /
Open / Precision are reported separately.

The adapter is attached with `adapter_loader.load_adapter`, which verifies the
weights actually move the logits — a no-op adapter must never be reported as a
trained model.
"""
from __future__ import annotations
import argparse, json, os, sys, collections
import torch, torch_npu
from transformers import AutoProcessor, AutoModelForImageTextToText

sys.path.insert(0, os.path.dirname(__file__))
from dataset import StepDataset, build_prompt
from adapter_loader import load_adapter, assert_effective

ACTION_CMDS = {"move_ee", "move_delta", "gripper", "home", "hold", "move_joints"}


def find_action(text: str):
    """Locate an action object anywhere in the output (tolerant of nesting)."""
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


def find_field(text: str, key: str):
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


def _partial(out_path, n, json_ok, cmd_ok, phase_ok, per_cat, conf):
    tp, fp, fn, tn = conf
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    json.dump({
        "partial": True, "n": n,
        "json_valid_rate": round(json_ok / max(1, n), 4),
        "action_command_acc": round(cmd_ok / max(1, n), 4),
        "phase_acc": round(phase_ok / max(1, n), 4),
        "failure_detection": {"precision": round(prec, 4), "recall": round(rec, 4),
                              "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "per_category": {k: {"n": v["n"], "json_rate": round(v["json"]/max(1,v["n"]),4),
                             "cmd_acc": round(v["cmd"]/max(1,v["n"]),4)}
                         for k, v in sorted(per_cat.items())},
    }, open(out_path, "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--base", default="models/Qwen3-VL-4B-Instruct")
    ap.add_argument("--manifest", default="data/manifests/steps_enriched.jsonl")
    ap.add_argument("--video-root", default="data/raw/videos")
    ap.add_argument("--frame-cache", default="data/frame_cache")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--img-size", type=int, default=336)
    ap.add_argument("--mode", default="action")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if args.adapter and args.adapter != "none":
        m = load_adapter(m, args.adapter)
    m = m.to("npu:0").eval()
    proc = AutoProcessor.from_pretrained(args.base)

    ds = StepDataset(args.manifest, args.video_root, val_ratio=0.0, is_val=False,
                     mode=args.mode, img_size=args.img_size,
                     cache_root=args.frame_cache, split_partition=["B"],
                     reason_manifest=("data/manifests/reasoning.jsonl"
                                      if args.mode == "reasoning" else None))
    # HARD: evaluation must run on the held-out half only. The previous version
    # passed no split_partition, so `is_val=True` merely took a 5 % val slice of
    # the *combined* A+B rows — i.e. the reported numbers were partly measured
    # on data the model had trained on.
    bad = {r.get("split") for r in ds.rows} - {"B"}
    assert not bad, f"评测集混入非 B 数据: {bad}"
    # stratified sampling across the five official categories so that a small n
    # still covers every dimension (first-N would only hit Generalization/Memory)
    by_cat = collections.defaultdict(list)
    for r in ds.rows:
        by_cat[r.get("category") or "?"].append(r)
    per = max(1, args.n // max(1, len(by_cat)))
    rows = []
    for c in sorted(by_cat):
        rows.extend(by_cat[c][:per])
    print(f"stratified: { {c: len(v[:per]) for c, v in sorted(by_cat.items())} }", flush=True)
    print(f"eval on {len(rows)} steps | adapter={args.adapter} | mode={args.mode}",
          flush=True)

    n = json_ok = cmd_ok = phase_ok = 0
    tp = fp = fn = tn = 0
    per_cat = collections.defaultdict(lambda: {"n": 0, "cmd": 0, "json": 0})
    preds = []

    for r in rows:
        ep = r["episode_id"]
        k = r.get("frame_index")
        imgs = ds._frames(ep, k)
        imgs = [i for i in imgs if i is not None]
        if len(imgs) != 3:
            continue
        prompt = build_prompt(r.get("instruction") or "",
                              r.get("history_actions") or [], args.mode)
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
        txt = proc.apply_chat_template([{"role": "user", "content": content}],
                                       tokenize=False, add_generation_prompt=True)
        inp = proc(text=[txt], images=imgs, return_tensors="pt").to("npu:0")
        # one-time guard: a checkpoint that does not change the logits must never
        # be scored, otherwise a no-op adapter would be reported as a trained model
        if not getattr(args, "_checked", False):
            if args.adapter and args.adapter != "none":
                base_for_check = AutoModelForImageTextToText.from_pretrained(
                    args.base, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("npu:0")
                assert_effective(base_for_check, m, inp)
                del base_for_check
            args._checked = True
        with torch.no_grad():
            # reasoning targets are longer (cognitive block + observed/why/plan +
            # action), so it needs the same budget as cognitive mode; 64 truncated
            # them and produced spurious "invalid JSON" cases.
            max_new = 64 if args.mode == "action" else 160
            g = m.generate(**inp, max_new_tokens=max_new, do_sample=False)
        out = proc.tokenizer.decode(g[0][inp["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
        n += 1
        cat = r.get("category") or "?"
        per_cat[cat]["n"] += 1

        act = find_action(out)
        if act is not None:
            json_ok += 1
            per_cat[cat]["json"] += 1
            truth_cmd = (r.get("action") or {}).get("command")
            if act.get("command") == truth_cmd:
                cmd_ok += 1
                per_cat[cat]["cmd"] += 1

        truth_ph = (r.get("cognition") or {}).get("phase")
        pred_ph = find_field(out, "phase")
        if pred_ph is not None and truth_ph is not None and pred_ph == truth_ph:
            phase_ok += 1

        tf = bool((r.get("cognition") or {}).get("failure_detected"))
        pf = find_field(out, "failure_detected")
        if isinstance(pf, bool):
            if pf and tf:
                tp += 1
            elif pf and not tf:
                fp += 1
            elif (not pf) and tf:
                fn += 1
            else:
                tn += 1

        preds.append({"episode_id": ep, "step": r["step"], "category": cat,
                      "pred": out[:400], "truth_action": r.get("action"),
                      "truth_phase": truth_ph, "truth_failure": tf})
        if n % 10 == 0:
            _partial(args.out, n, json_ok, cmd_ok, phase_ok, per_cat,
                     (tp, fp, fn, tn))
            print(f"  ...{n} done (json {json_ok/n:.2f} cmd {cmd_ok/n:.2f})",
                  flush=True)

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    res = {
        "adapter": args.adapter, "mode": args.mode, "n": n,
        "json_valid_rate": round(json_ok / max(1, n), 4),
        "action_command_acc": round(cmd_ok / max(1, n), 4),
        "phase_acc": round(phase_ok / max(1, n), 4),
        "failure_detection": {"precision": round(prec, 4), "recall": round(rec, 4),
                              "f1": round(f1, 4),
                              "tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "per_category": {k: {"n": v["n"],
                             "json_rate": round(v["json"] / max(1, v["n"]), 4),
                             "cmd_acc": round(v["cmd"] / max(1, v["n"]), 4)}
                         for k, v in sorted(per_cat.items())},
    }
    json.dump(res, open(args.out, "w"), indent=2)
    json.dump(preds[:300], open(args.out.replace(".json", "_preds.json"), "w"), indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()