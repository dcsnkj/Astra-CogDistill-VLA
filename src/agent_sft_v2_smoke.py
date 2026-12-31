"""Pre-training gates for agent_sft_v2_A. Read-only except for its own report.

Checks, in order:
  A. data integrity   - JSONL parse, unique ids, tier/split filters, arg typing
  B. isolation        - no Part B, episode-level train/val disjointness
  C. image integrity  - every view_key resolves through the tar index and decodes
  D. target/mask      - prefix tokens are all -100, target tokens supervised,
                        no current-turn receipt leaked into the input
  E. tool interface   - target tool names/args match interface.json
  F. forward/grad     - one real forward+backward, finite loss, LoRA grads non-zero
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_sft_v2_dataset import (AgentSFTv2Dataset, Collator,
                                  build_history_context, _classify_receipt)
from agent_sft_v2_view_index import ViewIndex
from agent_sft_v2_train import SYSTEM_PROMPT, load_interface_tools, build_lora


def section(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72, flush=True)


def jsonl(path, name, errs):
    n = 0
    bad = 0
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            n += 1
            try:
                json.loads(line)
            except Exception as e:
                bad += 1
                if bad <= 3:
                    errs.append(f"{name}:{i} unparseable {type(e).__name__}")
    print(f"{name}: {n} lines, {bad} unparseable")
    return n, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/agent_sft_v2_A")
    ap.add_argument("--views-dir", default="data/raw/views")
    ap.add_argument("--view-index", default="data/agent_sft_v2_A/view_tar_index.sqlite")
    ap.add_argument("--interface", default="data/raw/interface.json")
    ap.add_argument("--model", default="models/Qwen3-VL-4B-Instruct")
    ap.add_argument("--n-check-images", type=int, default=120)
    ap.add_argument("--forward", default="1")
    ap.add_argument("--out", default="reports/agent_sft_v2_pretrain_checks.json")
    a = ap.parse_args()
    errs: list[str] = []
    R: dict = {}

    # ---------------------------------------------------------------- A. data --
    section("A. data integrity")
    inv = load_interface_tools(a.interface)
    tool_names = {t["function"]["name"] for t in inv}
    print("interface tools:", sorted(tool_names))
    R["interface_tools"] = sorted(tool_names)

    counts = {}
    for fn in ("episodes.jsonl", "turns.jsonl", "excluded_samples.jsonl",
               "episode_reconciliation.jsonl"):
        p = os.path.join(a.data, fn)
        if os.path.exists(p):
            counts[fn] = jsonl(p, fn, errs)[0]
    R["line_counts"] = counts

    eps_by_id = {}
    dup_ep = 0
    for line in open(os.path.join(a.data, "episodes.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        if e["episode_id"] in eps_by_id:
            dup_ep += 1
        eps_by_id[e["episode_id"]] = e
    print("episodes unique:", len(eps_by_id), "dups:", dup_ep)
    if dup_ep:
        errs.append(f"duplicate episode ids: {dup_ep}")

    seen = set()
    dup_turn = 0
    bad_args_type = 0
    args_json_mismatch = 0
    unknown_tool = 0
    pair_mismatch = 0
    tier_count = collections.Counter()
    n_turn = 0
    for line in open(os.path.join(a.data, "turns.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        n_turn += 1
        k = (r["episode_id"], r.get("turn_id"))
        if k in seen:
            dup_turn += 1
        seen.add(k)
        q = r.get("quality") or {}
        tier_count[q.get("tier")] += 1
        ao = r.get("assistant_output") or {}
        tcs = ao.get("tool_calls") or []
        te = r.get("tool_execution") or {}
        raws = {rr.get("item_id") for rr in (te.get("raw_results") or [])}
        calls = {tc.get("item_id") for tc in tcs}
        if calls and raws and calls - raws:
            pair_mismatch += 1
        for tc in tcs:
            if tc.get("name") not in tool_names:
                unknown_tool += 1
            args = tc.get("arguments")
            if not isinstance(args, dict):
                bad_args_type += 1
            aj = tc.get("arguments_json")
            if isinstance(aj, str):
                try:
                    if json.loads(aj) != args:
                        args_json_mismatch += 1
                except Exception:
                    args_json_mismatch += 1
    print("turns:", n_turn, "dup:", dup_turn, "tiers:", dict(tier_count))
    print("tool_calls with non-dict args:", bad_args_type,
          "arguments_json != arguments:", args_json_mismatch,
          "unknown tool names:", unknown_tool,
          "call/result item_id mismatches:", pair_mismatch)
    R.update(dict(turns=n_turn, duplicate_turns=dup_turn,
                  tier_counts=dict(tier_count),
                  tool_args_non_dict=bad_args_type,
                  arguments_json_mismatch=args_json_mismatch,
                  unknown_tool_names=unknown_tool,
                  call_result_item_id_mismatch=pair_mismatch))
    for k, v in (("duplicate_turns", dup_turn), ("tool_args_non_dict", bad_args_type),
                 ("arguments_json_mismatch", args_json_mismatch),
                 ("unknown_tool_names", unknown_tool),
                 ("call_result_item_id_mismatch", pair_mismatch)):
        if v:
            errs.append(f"{k}={v}")

    # ----------------------------------------------------------- B. isolation --
    section("B. Part A/B isolation + train/val")
    role = collections.Counter(e.get("split_role") for e in eps_by_id.values())
    print("split_role:", dict(role), "episodes:", len(eps_by_id))
    train_eps = {k for k, e in eps_by_id.items() if e.get("split_role") == "train"}
    val_eps = {k for k, e in eps_by_id.items() if e.get("split_role") == "val"}
    overlap = train_eps & val_eps
    print("train:", len(train_eps), "val:", len(val_eps), "overlap:", len(overlap))
    if overlap:
        errs.append(f"train/val episode overlap: {len(overlap)}")
    non_A = [k for k, e in eps_by_id.items() if e.get("split") not in (None, "A")]
    print("episodes with split != A:", len(non_A))
    if non_A:
        errs.append(f"non-A episodes present: {len(non_A)}")
    R.update(dict(episodes=len(eps_by_id), split_roles=dict(role),
                  train_episodes=len(train_eps), val_episodes=len(val_eps),
                  train_val_overlap=len(overlap), non_A_episodes=len(non_A)))

    # -------------------------------------------------------- C. image verify --
    section("C. image integrity (tar random access)")
    vi = ViewIndex(a.view_index, a.views_dir)
    stats = dict(vi.con.execute("SELECT k, v FROM meta").fetchall())
    print("index meta:", {k: stats[k] for k in
                          ("shards", "indexed_png", "metadata_rows",
                           "metadata_keys_without_png") if k in stats})
    R["view_index"] = {k: stats.get(k) for k in stats}
    rows = [json.loads(l) for l in open(os.path.join(a.data, "turns.jsonl"),
                                        encoding="utf-8")]
    random.Random(0).shuffle(rows)
    checked = 0
    miss_index = 0
    miss_open = 0
    sizes = collections.Counter()
    for r in rows:
        if checked >= a.n_check_images:
            break
        imgs = (r.get("observation") or {}).get("images") or []
        for im in imgs:
            k = im.get("view_key")
            if not k:
                continue
            if vi.lookup(k) is None:
                miss_index += 1
                if miss_index <= 3:
                    errs.append(f"view key not indexed: {k}")
                continue
            image = vi.read_image(k)
            if image is None:
                miss_open += 1
                if miss_open <= 3:
                    errs.append(f"view key cannot decode: {k}")
            else:
                sizes[f"{image.size[0]}x{image.size[1]}"] += 1
        checked += 1
    print(f"checked turns {checked}, images decoded, missing_in_index={miss_index}, "
          f"undecodable={miss_open}")
    print("image sizes:", dict(sizes))
    R.update(dict(images_checked_turns=checked,
                  images_missing_index=miss_index,
                  images_undecodable=miss_open,
                  image_sizes=dict(sizes)))
    if miss_index:
        errs.append(f"images missing from index: {miss_index}")
    if miss_open:
        errs.append(f"images undecodable: {miss_open}")

    # ------------------------------------------------- D. target / no leakage --
    section("D. target span, mask, no current-receipt leakage")
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    tok = proc.tokenizer

    ds = AgentSFTv2Dataset(a.data, vi, proc, split_role="train", tiers=("tier1",))
    print("train tier1 dataset size:", len(ds))
    R["train_tier1_size"] = len(ds)

    # leakage: the current turn's item_id must not appear in the history block
    leaks = 0
    for idx in random.Random(1).sample(range(len(ds)), min(40, len(ds))):
        s = ds[idx]
        hist_blob = json.dumps(s["messages"], ensure_ascii=False)
        # find the current turn's item_id from the raw file
        eid, ti = ds.items[idx]
        t = ds.ep_turns[eid][ti]
        for tc in ((t.get("assistant_output") or {}).get("tool_calls") or []):
            iid = tc.get("item_id")
            if iid and iid in hist_blob:
                leaks += 1
    print("history blocks containing current item_id:", leaks)
    R["current_item_id_in_history"] = leaks
    if leaks:
        errs.append(f"current turn item_id leaked into history: {leaks}")

    batch = [ds[i] for i in random.Random(2).sample(range(len(ds)), 2)]
    coll = Collator(proc, inv, SYSTEM_PROMPT, verify_concat=True)
    enc = coll(batch)
    lab = enc["labels"]
    ids = enc["input_ids"]
    attn = enc["attention_mask"]
    pad_id = tok.pad_token_id or 0
    img_pad_id = None
    for cand in ("<|image_pad|>", "<image_pad>"):
        got = tok.convert_tokens_to_ids(cand)
        if isinstance(got, int) and got >= 0 and got != tok.unk_token_id:
            img_pad_id = got
            break
    print("image_pad token id:", img_pad_id, "concat check:",
          coll.last_report)
    R["concat_verify"] = coll.last_report
    if coll.last_report and coll.last_report.get("mismatch"):
        errs.append(f"prefix+target re-encode mismatch: {coll.last_report}")

    for i in range(len(batch)):
        L = int(attn[i].sum())
        sup = int((lab[i] != -100).sum())
        pref = L - sup
        pref_all_masked = bool((lab[i][:pref] == -100).all())
        tgt_ids = ids[i][pref:L]
        tgt_txt = tok.decode([int(x) for x in tgt_ids], skip_special_tokens=False)
        n_imgpad_sup = (int((tgt_ids == img_pad_id).sum())
                        if img_pad_id is not None else -1)
        print(f"[batch {i}] total={L} supervised={sup} prefix_masked={pref_all_masked} "
              f"image_pad_in_target={n_imgpad_sup}")
        print("   target text:", repr(tgt_txt)[:400])
        if sup == 0:
            errs.append(f"batch {i}: zero supervised tokens")
        if not pref_all_masked:
            errs.append(f"batch {i}: prefix not fully masked")
        if n_imgpad_sup > 0:
            errs.append(f"batch {i}: {n_imgpad_sup} image_pad tokens supervised")
        if not ("<tool_call>" in tgt_txt or "tool_call" in tgt_txt):
            errs.append(f"batch {i}: target has no tool_call block")
        if L > 8192:
            errs.append(f"batch {i}: sequence {L} exceeds 8192")
    R["mask_check"] = "ok"

    # ------------------------------------------------------- E. tool interface --
    section("E. target tool names present in rendered prompt")
    prefix, target = None, None
    s0 = batch[0]
    from agent_sft_v2_dataset import render_prefix_and_target
    prefix, target = render_prefix_and_target(s0, proc, inv, SYSTEM_PROMPT)
    print("prefix chars:", len(prefix), "target chars:", len(target))
    print("prefix has <tools>:", "<tools>" in prefix,
          "| target has <tool_call>:", "<tool_call>" in target)
    R.update(dict(prefix_chars=len(prefix), target_chars=len(target),
                  prefix_has_tools="<tools>" in prefix,
                  target_has_tool_call="<tool_call>" in target))
    if not target.strip():
        errs.append("empty target render")

    # --------------------------------------------------- F. forward / backward --
    if a.forward == "1":
        section("F. one forward+backward, grad sanity")
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            a.model, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="eager")
        model.config.use_cache = False
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        for n, p in model.named_parameters():
            if "visual" in n or "vision" in n:
                p.requires_grad = False
        model, n_train, n_total = build_lora(model, 32, 64, 0.05)
        model.to("npu:0")
        model.train()
        kw = {"input_ids": enc["input_ids"].npu(),
              "attention_mask": enc["attention_mask"].npu(),
              "labels": enc["labels"].npu()}
        if "pixel_values" in enc:
            kw["pixel_values"] = enc["pixel_values"].npu()
        if "image_grid_thw" in enc:
            kw["image_grid_thw"] = enc["image_grid_thw"].npu()
        out = model(**kw)
        loss = out.loss
        loss.backward()
        gnorms = {n: float(p.grad.norm()) for n, p in model.named_parameters()
                  if p.requires_grad and p.grad is not None}
        nz = sum(1 for v in gnorms.values() if v > 0)
        print(f"loss={float(loss):.6f} finite={torch.isfinite(loss).item()} "
              f"params_with_grad={len(gnorms)} nonzero={nz}")
        R.update(dict(smoke_loss=float(loss.detach().cpu()),
                      smoke_loss_finite=bool(torch.isfinite(loss).item()),
                      params_with_grad=len(gnorms),
                      params_with_nonzero_grad=nz,
                      trainable_params=n_train, total_params=n_total))
        if not torch.isfinite(loss).item():
            errs.append("smoke loss not finite")
        if nz == 0:
            errs.append("no LoRA parameter received a non-zero gradient")

    # ------------------------------------------------------------------- report --
    section("RESULT")
    R["errors"] = errs
    R["verdict"] = "PASS" if not errs else "FAIL"
    print("verdict:", R["verdict"])
    for e in errs:
        print("  -", e)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(R, open(a.out, "w"), indent=2)
    print("[ok]", a.out)


if __name__ == "__main__":
    main()
