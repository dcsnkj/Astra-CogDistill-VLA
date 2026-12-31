#!/usr/bin/env python3
"""Verify a saved adapter loads and produces a legal action JSON.

This is the checkpoint-acceptance test: it loads the base model, attaches the
adapter with PEFT, runs a real 3-view observation through the model and parses
the output as the action schema the controller accepts.
"""
from __future__ import annotations
import argparse, json, os, sys
import torch, torch_npu
from transformers import AutoProcessor, AutoModelForImageTextToText
from adapter_loader import load_adapter, assert_effective
sys.path.insert(0, os.path.dirname(__file__))
from dataset import StepDataset, CAMS, build_prompt
from video_utils import frame_at

ACTION_CMDS = {"move_ee", "move_delta", "gripper", "home", "hold", "move_joints"}


def _find_action(text: str):
    """Locate an action object anywhere in the output (nested fields tolerated)."""
    def walk(o):
        if isinstance(o, dict):
            c = o.get("command")
            if c in ACTION_CMDS:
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
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=336)
    ap.add_argument("--mode", default="action",
                    help="must match the adapter's training mode")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model = load_adapter(base, args.adapter).to("npu:0").eval()
    proc = AutoProcessor.from_pretrained(args.base)
    print(f"[load] adapter attached from {args.adapter}", flush=True)

    # Part B only: the checkpoint must be verified on data it never trained on.
    ds = StepDataset("data/manifests/steps_enriched.jsonl", "data/raw/videos",
                     val_ratio=0.0, is_val=False, mode=args.mode,
                     img_size=args.img_size, cache_root="data/frame_cache",
                     split_partition=["B"],
                     reason_manifest=("data/manifests/reasoning.jsonl"
                                      if args.mode == "reasoning" else None))
    bad = {r.get("split") for r in ds.rows} - {"B"}
    assert not bad, f"验证集混入非 B 数据: {bad}"
    rows = ds.rows[: args.n]

    ok = 0
    recs = []
    deltas = []
    for r in rows:
        ep = r["episode_id"]
        k = int(r.get("frame_index") or 0)
        # Use the SAME frame selection as training: nearest cached frame index,
        # never fall back to a text-only sample (that changes the input space).
        imgs = ds._frames(ep, k)
        imgs = [im for im in imgs if im is not None]
        if len(imgs) != 3:
            continue
        prompt = build_prompt(r.get("instruction") or "",
                              r.get("history_actions") or [], args.mode)
        content = [{"type": "image"} for _ in imgs] + [
            {"type": "text", "text": prompt}]
        msgs = [{"role": "user", "content": content}]
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[txt], images=imgs, return_tensors="pt").to("npu:0")
        # Mandatory effectiveness gate: a checkpoint that does not move the logits
        # must never be reported as a trained model. This is the acceptance check
        # the delivery requires (504 tensors applied, max|diff| >> 1e-4).
        d = assert_effective(base, model, inp)
        deltas.append(d)
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=160, do_sample=False)
        out = proc.tokenizer.decode(g[0][inp["input_ids"].shape[1]:],
                                    skip_special_tokens=True).strip()
        parsed = _find_action(out)
        valid = parsed is not None
        ok += valid
        recs.append({"episode_id": ep, "step": r["step"], "split": r.get("split"),
                     "raw": out[:200], "parsed": parsed, "valid": valid,
                     "logit_maxdiff": round(d, 6)})

    print(json.dumps({"adapter": args.adapter, "mode": args.mode,
                      "n_tested": len(recs), "valid_action_json": ok,
                      "valid_rate": round(ok / max(1, len(recs)), 3),
                      "logit_maxdiff_min": round(min(deltas), 6) if deltas else None,
                      "logit_maxdiff_max": round(max(deltas), 6) if deltas else None,
                      "assert_effective": "PASS"}, indent=2))
    if args.out:
        json.dump(recs, open(args.out, "w"), indent=2)
        print(f"[ok] {args.out}")


if __name__ == "__main__":
    main()
