#!/usr/bin/env python3
"""Verify each of the five losses really drives gradients (task §6.4).

Memory-safe design: instead of retain_graph over five backwards, it runs ONE
fresh forward per supervision term (gradient checkpointing enabled exactly as in
training, micro-batch 1). For each term it records the LoRA gradient norm, so we
can prove every term reaches the parameters rather than being logged only.

Also verifies:
  * every term has tokens > 0 (none silently all -100)
  * every term loss is finite and > 0
  * the combined L_total = L_action + Σλ·L_cog produces a finite non-zero grad
"""
import os
import sys

P = "/home/ma-user/work/liwenhao/<WORKSPACE_ID>/Astra-CogDistill-VLA"
if not os.path.isdir(P):
    P = "/path/to/workspace/Astra-CogDistill-VLA"
sys.path.insert(0, os.path.join(P, "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

from agent_sft_v2_cog_dataset import AgentSFTv2Dataset, Collator  # noqa: E402
from agent_sft_v2_cog_view_index import ViewIndex  # noqa: E402
from agent_sft_v2_cog_train import (SYSTEM_PROMPT, build_lora,  # noqa: E402
                                    compute_losses, load_interface_tools)

LAMBDAS = {"feedback": 1.0, "observed": 1.0, "why": 1.0, "plan": 1.0}
KINDS = ("feedback", "observed", "why", "plan", "action")


def span_of(kind, meta, L):
    P_ = int(meta.get("P", 0))
    T_ = int(meta.get("T", 0))
    spans = meta.get("spans") or {}
    if kind == "action":
        sp = spans.get("action_text")
        return (int(sp[0]) + P_, P_ + max(T_, 1)) if sp else None
    sp = spans.get(kind)
    if not sp or sp[1] is None or sp[1] <= sp[0]:
        return None
    return (sp[0] + P_, sp[1] + P_)


def term_loss(logits, labels, lo, hi):
    """Mean CE over [lo,hi) with the causal shift applied."""
    L = int(logits.shape[1])
    lo = max(1, lo)
    hi = min(hi, L)
    if hi <= lo:
        return None, 0
    lg = logits[0, lo - 1:hi - 1]
    lb = labels[0, lo:hi]
    m = lb != -100
    if not m.any():
        return None, 0
    return F.cross_entropy(lg[m], lb[m], reduction="mean"), int(m.sum())


def main():
    torch.npu.set_device(0)
    proc = AutoProcessor.from_pretrained(
        os.path.join(P, "models/Qwen3-VL-4B-Instruct"), local_files_only=True,
        min_pixels=200704, max_pixels=802816)
    tools = load_interface_tools(os.path.join(P, "data/raw/interface.json"))
    vi = ViewIndex(os.path.join(P, "data/agent_sft_v2_A/view_tar_index.sqlite"),
                   os.path.join(P, "data/raw/views"))
    ds = AgentSFTv2Dataset(os.path.join(P, "data/agent_sft_v2_A"), vi, proc,
                           split_role="train", tiers=("tier1",), rank=0,
                           world=1, cog_dir=os.path.join(P, "data/agent_sft_v2_A_cog"))

    # pick a turn that has ALL five spans non-empty
    coll = Collator(proc, tools, SYSTEM_PROMPT, max_len=8192)
    sample = None
    for i in range(0, min(len(ds), 200)):
        s = ds[i]
        blk = s.get("cog_blocks") or {}
        if all((blk.get(k) or {}).get("text") for k in
               ("feedback", "observed", "why", "plan")):
            sample = s
            break
    sample = sample or ds[0]
    batch = coll([sample])
    meta = batch["_meta"][0]
    print(f"sample: {sample['episode_id']} turn {sample['turn_id']} "
          f"images={sample['n_images']} T={meta['T']}")
    print(f"spans: {meta['spans']}")

    base = AutoModelForImageTextToText.from_pretrained(
        os.path.join(P, "models/Qwen3-VL-4B-Instruct"), local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="eager")
    # Match the trainer's ORDER exactly: enable gradient checkpointing on the
    # RAW model, then freeze vision, then wrap with LoRA, then move to NPU.
    # Doing it in the other order (checkpointing on the PeftModel, or moving to
    # NPU first) leaves checkpointing ineffective and the activations OOM.
    base.config.use_cache = False
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    base.gradient_checkpointing_enable()
    for n, p in base.named_parameters():
        if "visual" in n or "vision" in n:
            p.requires_grad = False
    model, n_train, _ = build_lora(base, 32, 64, 0.0)
    model.to("npu:0")
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]

    ids = batch["input_ids"].npu()
    attn = batch["attention_mask"].npu()
    labels = batch["labels"].npu()
    kw = {"input_ids": ids, "attention_mask": attn}
    if batch.get("pixel_values") is not None:
        kw["pixel_values"] = batch["pixel_values"].npu()
    if batch.get("image_grid_thw") is not None:
        kw["image_grid_thw"] = batch["image_grid_thw"].npu()

    print(f"\nsupervised tokens total: {int((labels != -100).sum())}")
    assert int((labels != -100).sum()) > 0, "no supervised tokens"

    def grad_norm():
        t = 0.0
        for p in params:
            if p.grad is not None:
                t += float(p.grad.detach().float().pow(2).sum().cpu())
        return t ** 0.5

    ok = True
    print("\n== per-term: fresh forward + backward, LoRA grad norm ==")
    for kind in KINDS:
        sp = span_of(kind, meta, int(ids.shape[1]))
        if sp is None:
            print(f"  L_{kind:9s} FAIL(no span)")
            ok = False
            continue
        model.zero_grad(set_to_none=True)
        out = model(**kw)
        loss, ntok = term_loss(out.logits, labels, sp[0], sp[1])
        del out
        if loss is None or ntok == 0:
            print(f"  L_{kind:9s} FAIL(no supervised tokens in span)")
            ok = False
            continue
        val = float(loss.detach().cpu())
        loss.backward()
        g = grad_norm()
        model.zero_grad(set_to_none=True)
        fin = torch.isfinite(torch.tensor(val)).item()
        good = fin and g > 0 and val > 0
        print(f"  L_{kind:9s} tokens={ntok:4d} loss={val:8.4f} "
              f"grad_norm={g:.4e}  {'OK' if good else 'FAIL'}")
        if not good:
            ok = False

    print("\n== combined L_total = L_action + Σλ·L_cognition ==")
    model.zero_grad(set_to_none=True)
    out = model(**kw)
    total, stats, _ = compute_losses(out.logits, labels,
                                     batch.get("_meta"), LAMBDAS)
    del out
    tv = float(total.detach().cpu())
    total.backward()
    gt = grad_norm()
    print(f"  L_total={tv:.4f} grad_norm={gt:.4e}")
    print(f"  per-term reported: " +
          "  ".join(f"{k}={stats[k]['loss']}" for k in KINDS))
    if not (gt > 0 and torch.isfinite(torch.tensor(tv)).item()):
        ok = False
        print("  FAIL: combined loss/grad invalid")

    print("\nGRADIENT VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
