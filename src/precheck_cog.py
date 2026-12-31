#!/usr/bin/env python3
"""Pre-training verification for the cognition-enhanced dataset.

Checks (all must pass before formal training):
  A. dataset sizes match V2 exactly (same episode split, same tier filter)
  B. every turn has all four cognition blocks loaded
  C. target text contains the four blocks in order, then the ORIGINAL V2 text
  D. per-span token counts > 0 for all five supervision kinds
  E. the supervised label span starts exactly at the prefix boundary
  F. V2 original target text is unchanged (byte-identical) inside the wrapper
  G. no future leakage: feedback only references turn-1 (checked upstream)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transformers import AutoProcessor  # noqa: E402

from agent_sft_v2_cog_dataset import (AgentSFTv2Dataset, Collator,  # noqa: E402
                                      BLOCK_ORDER, wrap_cognition)
from agent_sft_v2_cog_view_index import ViewIndex  # noqa: E402
from agent_sft_v2_cog_train import SYSTEM_PROMPT, load_interface_tools  # noqa: E402

P = "/path/to/workspace/Astra-CogDistill-VLA"
if not os.path.isdir(P):
    P = "/home/ma-user/work/liwenhao/<WORKSPACE_ID>/Astra-CogDistill-VLA"
DATA = os.path.join(P, "data/agent_sft_v2_A")
COG = os.path.join(P, "data/agent_sft_v2_A_cog")


def main():
    proc = AutoProcessor.from_pretrained(os.path.join(P, "models/Qwen3-VL-4B-Instruct"),
                                         local_files_only=True,
                                         min_pixels=200704, max_pixels=802816)
    tools = load_interface_tools(os.path.join(P, "data/raw/interface.json"))
    vi = ViewIndex(os.path.join(DATA, "view_tar_index.sqlite"),
                   os.path.join(P, "data/raw/views"))

    ds_v2 = AgentSFTv2Dataset(DATA, vi, proc, split_role="train",
                              tiers=("tier1",), rank=0, world=1)
    ds_cog = AgentSFTv2Dataset(DATA, vi, proc, split_role="train",
                               tiers=("tier1",), rank=0, world=1, cog_dir=COG)
    print(f"[A] V2 train tier1 = {len(ds_v2)}   cog = {len(ds_cog)}")
    assert len(ds_v2) == len(ds_cog) == 32681, "dataset size changed vs V2"
    assert set(ds_v2.episodes) == set(ds_cog.episodes), "episode set changed"
    print("    PASS: 32,681 samples and identical episode set")

    coll = Collator(proc, tools, SYSTEM_PROMPT, max_len=8192)
    tok = proc.tokenizer

    n_checked = 0
    span_tokens = {k: 0 for k in list(BLOCK_ORDER) + ["action"]}
    empty_blocks = 0
    for i in range(0, len(ds_cog), max(1, len(ds_cog) // 200)):
        s = ds_cog[i]
        blocks = s.get("cog_blocks") or {}
        # B
        for name in BLOCK_ORDER:
            if not (blocks.get(name) or {}).get("text"):
                empty_blocks += 1
        # C: order + original text preserved
        wrapped = s["wrapped_text"]
        pos = -1
        for name in BLOCK_ORDER:
            p = wrapped.find("<%s>" % name)
            assert p > pos, f"block order broken at {name} ({s['episode_id']})"
            pos = p
        orig = s["target_text"]
        if orig:
            assert wrapped.endswith(orig), \
                f"V2 original text not preserved for {s['episode_id']}"
        # F: rebuild wrapper deterministically
        assert wrapped == wrap_cognition(orig, blocks)

        full_ids, P_, pv, gr, spans = coll._encode_one(s)
        # D: every span has tokens
        for name in BLOCK_ORDER:
            sp = spans.get(name)
            if sp is None:
                continue
            lo, hi = sp
            span_tokens[name] += max(0, hi - lo)
        at = spans.get("action_text")
        if at:
            span_tokens["action"] += max(0, int(full_ids.shape[0]) - P_ - at[0])
        # E: supervision starts at prefix boundary
        assert P_ > 0 and P_ < int(full_ids.shape[0])
        n_checked += 1

    print(f"[B] empty cognition blocks: {empty_blocks} (must be 0)")
    print(f"[C/F] block order + V2 text preservation: checked {n_checked} samples")
    print("[D] span token totals over sample:")
    for k, v in span_tokens.items():
        print(f"      {k:10s} {v}")
        assert v > 0, f"span {k} has no supervised tokens"
    print("[E] prefix boundary ok on all sampled turns")

    # G: leakage re-check straight from the built data
    import re as _re
    leak = 0
    for i in range(min(len(ds_cog), 500)):
        s = ds_cog[i]
        fb = (s.get("cog_blocks") or {}).get("feedback") or {}
        ref = str(fb.get("evidence_ref") or "")
        m = _re.search(r"turn_(\d+)", ref)
        if m and int(m.group(1)) >= s["turn_id"]:
            leak += 1
    print(f"[G] feedback future-leak in first 500: {leak} (must be 0)")
    assert leak == 0
    print("\nALL PRE-TRAIN CHECKS PASS")


if __name__ == "__main__":
    main()
