"""LoRA SFT for Qwen3-VL on RoboDojo step-level samples (Ascend NPU).

Modes
  action    : target = action JSON only            (Model A)
  cognitive : target = cognitive JSON + action JSON (Model B)

Loss is assistant-token cross-entropy; the action field is always included and the
cognitive fields carry the extra weight in `cognitive` mode, implemented by a
per-token weight vector derived from where the cognitive block sits.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import torch, torch_npu
from torch.utils.data import DataLoader
from transformers import AutoProcessor, AutoModelForImageTextToText, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(__file__))
from dataset import StepDataset

IGNORE = -100


def build_batch(batch, processor, max_len):
    texts, imgs_all = [], []
    for b in batch:
        imgs = [im for im in b["images"] if im is not None]
        imgs_all.append(imgs)
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": b["prompt"]}]
        msgs = [{"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": b["target"]}]}]
        texts.append(processor.apply_chat_template(msgs, tokenize=False))
    enc = processor(text=texts, images=imgs_all, return_tensors="pt",
                    padding=True, truncation=True, max_length=max_len)
    return enc


def labels_from_batch(enc, batch, processor, tokenizer, weights):
    """Assistant-only labels + per-token cognitive weighting.

    We rebuild each sequence once more without padding to find the assistant
    span; that span is the only supervised region.
    """
    ids = enc["input_ids"]
    lab = torch.full_like(ids, IGNORE)
    w = torch.zeros_like(ids, dtype=torch.float)
    for i, b in enumerate(batch):
        full = tokenizer(b["prompt"] + b["target"], add_special_tokens=False)["input_ids"]
        tgt = tokenizer(b["target"], add_special_tokens=False)["input_ids"]
        n_t = len(tgt)
        # supervise the last n_t tokens of the real (unpadded) sequence
        L = int(enc["attention_mask"][i].sum())
        start = max(0, L - n_t)
        lab[i, start:L] = ids[i, start:L]
        w[i, start:L] = weights["action"]
        if weights["cognitive"] > 0:
            # cognitive block is everything before the last line (the action JSON)
            cog_lines = b["target"].rsplit("\n", 1)[0]
            n_cog = len(tokenizer(cog_lines, add_special_tokens=False)["input_ids"])
            c_start = max(start, L - n_t)
            c_end = min(L, start + n_cog)
            if c_end > c_start:
                w[i, c_start:c_end] = weights["cognitive"]
    return lab, w



def _save_fast(model, path, base_model):
    """Write ONLY the LoRA adapter.

    `model.save_pretrained` on a PeftModel also stages the 4.4B base weights,
    which on this NPU + SFS setup takes long enough to stall the training loop.
    Saving the adapter state_dict directly is ~264 MB and near-instant.
    """
    import json as _json
    os.makedirs(path, exist_ok=True)
    sd = {k: v.detach().to("cpu") for k, v in model.state_dict().items()
          if "lora_" in k}
    from safetensors.torch import save_file
    save_file(sd, os.path.join(path, "adapter_model.safetensors"))
    cfg = model.peft_config[list(model.peft_config)[0]]
    _json.dump({
        "peft_type": "LORA", "task_type": "CAUSAL_LM",
        "r": cfg.r, "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout, "bias": cfg.bias,
        "target_modules": list(cfg.target_modules) if isinstance(cfg.target_modules, (list, tuple, set)) else cfg.target_modules,
        "base_model_name_or_path": base_model, "inference_mode": True,
    }, open(os.path.join(path, "adapter_config.json"), "w"), indent=2)
    # keep the processor/tokenizer next to the adapter for standalone loading
    try:
        from transformers import AutoProcessor
        AutoProcessor.from_pretrained(base_model).save_pretrained(path)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["action", "cognitive", "reasoning"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="models/Qwen3-VL-4B-Instruct")
    ap.add_argument("--manifest", default="data/manifests/steps_enriched.jsonl")
    ap.add_argument("--video-root", default="data/raw/videos")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr_lora", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--img-size", type=int, default=336)
    ap.add_argument("--frame-cache", default="data/frame_cache")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--log-steps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lam-action", type=float, default=1.0)
    ap.add_argument("--lam-cog", type=float, default=1.7)
    ap.add_argument("--lam-reason", type=float, default=0.5)
    ap.add_argument("--reason-manifest", default="data/manifests/reasoning.jsonl")
    ap.add_argument("--reasoning-required", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.npu.set_device(0)
    proc = AutoProcessor.from_pretrained(args.model)
    tok = proc.tokenizer

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    tgt_mods = []
    for n, _ in model.named_modules():
        if ".language_model." in n and n.endswith(("q_proj", "k_proj", "v_proj", "o_proj",
                                                   "gate_proj", "up_proj", "down_proj")):
            tgt_mods.append(n)
    print(f"[lora] matched {len(tgt_mods)} modules", flush=True)
    assert tgt_mods, "no LoRA target modules matched"
    lcfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                      bias="none", task_type="CAUSAL_LM", target_modules=tgt_mods)
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    model.to("npu:0")

    # train ONLY on Part A. Part B is the held-out test half and must never be
    # seen during training (it was silently included before this fix).
    ds = StepDataset(args.manifest, args.video_root, val_ratio=0.05, is_val=False,
                     mode=args.mode, img_size=args.img_size,
                     cache_root=args.frame_cache, split_partition=["A"],
                     reason_manifest=(args.reason_manifest
                                      if args.mode == "reasoning" else None),
                     reasoning_required=args.reasoning_required)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    pin_memory=False, drop_last=True,
                    collate_fn=lambda b: b)
    steps_per_epoch = math.ceil(len(dl) / args.accum)
    total = args.max_steps or int(steps_per_epoch * args.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr_lora, weight_decay=0.01)
    sch = get_cosine_schedule_with_warmup(opt, int(total * args.warmup), total)

    # reasoning mode supervises the cognitive block at a LOWER weight than the
    # action, so an explanation can never dominate the motor output.
    weights = {"action": args.lam_action,
               "cognitive": (args.lam_cog if args.mode == "cognitive"
                             else (args.lam_reason if args.mode == "reasoning" else 0.0))}

    log = open(os.path.join(args.out, "train.log"), "a")
    def L(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    L(json.dumps({"event": "start", "mode": args.mode, "n_train": len(ds),
                  "total_steps": total, "bs": args.bs, "accum": args.accum,
                  "lora": len(tgt_mods), "weights": weights}, ensure_ascii=False))

    gstep = 0; t0 = time.time(); run = 0.0; nrun = 0
    model.train()
    for ep in range(int(math.ceil(args.epochs)) if args.epochs > 1 else 1):
        for bi, batch in enumerate(dl):
            enc = build_batch(batch, proc, args.max_len)
            lab, w = labels_from_batch(enc, batch, proc, tok, weights)
            enc = {k: (v.to("npu:0") if hasattr(v, "to") else v) for k, v in enc.items()}
            lab = lab.to("npu:0"); w = w.to("npu:0")
            out = model(**enc, labels=lab, use_cache=False)
            # weighted CE from the per-token logits
            logits = out.logits[:, :-1].float()
            tgt = lab[:, 1:]
            ww = w[:, 1:]
            lp = torch.nn.functional.log_softmax(logits, dim=-1)
            nll = -lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            mask = (tgt != IGNORE).float()
            denom = (ww * mask).sum().clamp(min=1e-6)
            loss = (nll * ww * mask).sum() / denom
            (loss / args.accum).backward()
            run += loss.item(); nrun += 1
            if (bi + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep % args.log_steps == 0:
                    L(json.dumps({"step": gstep, "loss": round(run / max(1, nrun), 5),
                                  "lr": round(sch.get_last_lr()[0], 8),
                                  "elapsed_s": round(time.time() - t0, 1)}))
                    run = 0.0; nrun = 0
                if gstep % args.save_steps == 0:
                    p = os.path.join(args.out, f"ckpt-{gstep}")
                    _save_fast(model, p, args.model)
                    L(json.dumps({"event": "save", "path": p, "step": gstep}))
                if args.max_steps and gstep >= args.max_steps:
                    break
        if args.max_steps and gstep >= args.max_steps:
            break
    p = os.path.join(args.out, "final")
    _save_fast(model, p, args.model)
    L(json.dumps({"event": "done", "path": p, "steps": gstep,
                  "elapsed_s": round(time.time() - t0, 1)}))
    json.dump({"mode": args.mode, "steps": gstep, "n_train": len(ds),
               "elapsed_s": round(time.time() - t0, 1)},
              open(os.path.join(args.out, "run_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
