"""Offline (CPU-only) batch-building soak: exercises the REAL dataset+collator
over many samples and reports the distributions the trainer will see.

No NPU needed, so it runs while the notebook's cards are busy.
"""
from __future__ import annotations
import argparse, collections, json, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_sft_v2_dataset import (AgentSFTv2Dataset, Collator,
                                  render_prefix_and_target)
from agent_sft_v2_view_index import ViewIndex
from agent_sft_v2_train import SYSTEM_PROMPT, load_interface_tools

P = "/path/to/workspace/Astra-CogDistill-VLA"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--out", default="reports/agent_sft_v2_batchsoak.json")
    a = ap.parse_args()

    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(os.path.join(P, "models/Qwen3-VL-4B-Instruct"),
                                        local_files_only=True)
    tok = proc.tokenizer
    tools = load_interface_tools(os.path.join(P, "data/raw/interface.json"))
    vi = ViewIndex(os.path.join(P, "data/agent_sft_v2_A/view_tar_index.sqlite"),
                   os.path.join(P, "data/raw/views"))
    ds = AgentSFTv2Dataset(os.path.join(P, "data/agent_sft_v2_A"), vi, proc,
                           split_role="train", tiers=("tier1",))
    coll = Collator(proc, tools, SYSTEM_PROMPT, verify_concat=True)
    print("dataset:", len(ds))

    idxs = random.Random(7).sample(range(len(ds)), min(a.n, len(ds)))
    tot_len, tot_tgt, n_img = [], [], []
    tools_seen = collections.Counter()
    tier_seen = collections.Counter()
    bad = []
    t0 = time.time()
    for j in range(0, len(idxs), a.bs):
        chunk = [ds[i] for i in idxs[j:j + a.bs]]
        enc = coll(chunk)
        rep = coll.last_report or {}
        if rep.get("mismatch"):
            bad.append(("concat_mismatch", rep))
        lab, ids, attn = enc["labels"], enc["input_ids"], enc["attention_mask"]
        pad_id = tok.pad_token_id or 0
        for k, m in enumerate(enc["_meta"]):
            L = int(attn[k].sum())
            sup = int((lab[k] != -100).sum())
            tot_len.append(L); tot_tgt.append(sup); n_img.append(m["n_images"])
            tier_seen[chunk[k]["tier"]] += 1
            for tc in chunk[k]["target_calls"]:
                tools_seen[tc["function"]["name"]] += 1
            tgt_ids = ids[k][L - sup:L]
            tgt_txt = tok.decode([int(x) for x in tgt_ids], skip_special_tokens=False)
            if sup == 0:
                bad.append(("zero_target", chunk[k]["episode_id"], chunk[k]["turn_id"]))
            if "<tool_call>" not in tgt_txt and chunk[k]["target_calls"]:
                bad.append(("no_tool_call_block", chunk[k]["episode_id"],
                            chunk[k]["turn_id"], tgt_txt[:120]))
            if L > 8192:
                bad.append(("too_long", L, chunk[k]["episode_id"], chunk[k]["turn_id"]))

    def stats(v):
        v = sorted(v)
        if not v:
            return {}
        q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
        return dict(n=len(v), min=v[0], p50=q(.5), p90=q(.9), p99=q(.99),
                    max=v[-1], mean=round(sum(v) / len(v), 1))

    R = dict(samples=len(idxs), seq_len=stats(tot_len), target_tokens=stats(tot_tgt),
             images=stats(n_img), tools=dict(tools_seen), tiers=dict(tier_seen),
             problems=bad[:20], n_problems=len(bad),
             elapsed_s=round(time.time() - t0, 1))
    print(json.dumps(R, indent=2, ensure_ascii=False))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(R, open(os.path.join(P, a.out), "w"), indent=2)
    print("[ok]", a.out)


if __name__ == "__main__":
    main()
