"""Validate manual KV-cache decoding against generate() for Qwen3-VL.

The previous ensemble decoder had two fatal problems:
  1. it called model(input_ids=...) WITHOUT the images, so the logits came from a
     text-only path that does not match how the model was trained;
  2. it recomputed the whole sequence at every token (no KV cache), which is
     O(n^2) and is why it never finished.

This script proves the correct approach works: prefill once with the multimodal
prompt, capture past_key_values, then feed one token at a time reusing the cache.
If manual decoding reproduces generate()'s greedy output, the mechanism is sound
and can be used for a true logit-space ensemble.
"""
import sys, os
import torch, torch_npu
from transformers import AutoProcessor, AutoModelForImageTextToText

sys.path.insert(0, "src")
from dataset import StepDataset, build_prompt
from adapter_loader import load_adapter

BASE = "models/Qwen3-VL-4B-Instruct"


def main():
    proc = AutoProcessor.from_pretrained(BASE)
    tok = proc.tokenizer
    m = AutoModelForImageTextToText.from_pretrained(
        BASE, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    m = load_adapter(m, "checkpoints/qwen35_action_sft/shard_0/final").to("npu:0").eval()

    ds = StepDataset("data/manifests/steps_enriched.jsonl", "data/raw/videos",
                     val_ratio=0.05, is_val=True, mode="action",
                     img_size=336, cache_root="data/frame_cache")
    r = ds.rows[0]
    imgs = [i for i in ds._frames(r["episode_id"], r.get("frame_index")) if i is not None]
    prompt = build_prompt(r.get("instruction") or "", r.get("history_actions") or [], "action")
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
    txt = proc.apply_chat_template([{"role": "user", "content": content}],
                                   tokenize=False, add_generation_prompt=True)
    enc = proc(text=[txt], images=imgs, return_tensors="pt")
    dev = {k: v.to("npu:0") for k, v in enc.items()}
    prompt_len = dev["input_ids"].shape[1]
    print(f"prompt tokens: {prompt_len}", flush=True)

    MAX_NEW = 12

    # ---------- reference: generate() ----------
    with torch.no_grad():
        g = m.generate(**dev, max_new_tokens=MAX_NEW, do_sample=False)
    ref = tok.decode(g[0][prompt_len:], skip_special_tokens=True)
    print(f"[generate] {ref[:100]!r}", flush=True)

    # ---------- manual KV-cache decode ----------
    with torch.no_grad():
        out = m(**dev, use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :].float()
        attn = dev["attention_mask"]
        ids = dev["input_ids"]
        got = []
        # cache_position must advance with the cache, otherwise the multimodal
        # rope positions are recomputed from 0 and the decode drifts (10/12 match)
        pos = torch.arange(prompt_len, device="npu:0")
        for step in range(MAX_NEW):
            nxt = logits.argmax(-1, keepdim=True)
            got.append(int(nxt))
            ids = torch.cat([ids, nxt], dim=1)
            attn = torch.cat([attn, torch.ones((1, 1), dtype=attn.dtype,
                                               device=attn.device)], dim=1)
            cur_pos = torch.tensor([prompt_len + step], device="npu:0")
            o = m(input_ids=ids[:, -1:], past_key_values=past, use_cache=True,
                  attention_mask=attn, cache_position=cur_pos)
            past = o.past_key_values
            logits = o.logits[:, -1, :].float()
    man = tok.decode(torch.tensor(got), skip_special_tokens=True)
    print(f"[manual  ] {man[:100]!r}", flush=True)

    if man.strip() == ref.strip():
        print("\nPASS  manual KV-cache decoding reproduces generate() exactly")
    else:
        print("\nDIFF  manual and generate disagree:")
        print(f"  ref={ref[:120]}")
        print(f"  man={man[:120]}")
        # still report token-level agreement
        ref_ids = g[0][prompt_len:].tolist()
        n = min(len(ref_ids), len(got))
        same = sum(1 for i in range(n) if ref_ids[i] == got[i])
        print(f"  token agreement: {same}/{n}")


if __name__ == "__main__":
    main()
