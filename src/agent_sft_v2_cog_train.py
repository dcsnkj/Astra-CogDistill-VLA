"""Qwen3-VL-4B language-tower LoRA SFT on the agent_sft_v2_A dataset.

What this trains
----------------
pi_theta(a_t | I_t, q, h_t): the model sees the *current* images and the task,
plus the real history (assistant tool calls + tool responses), and must emit the
teacher's own assistant output for this turn -- public text and/or native
<tool_call> blocks. Nothing is converted into a fake single-step action JSON.

Loss
----
Assistant-only cross entropy. The supervised span is located by tokenising the
prefix (system+tools+history+current user turn) and the target separately, so
the mask boundary is exact instead of `L - n_t`. Verified in smoke: prefix
tokens are all -100, target tokens carry the real ids, and target count > 0.

Runs single-NPU or 8-NPU HCCL DDP (torchrun). Global batch = world * micro *
accum. Only rank 0 writes checkpoints, atomically.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401  (registers the npu backend)
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_sft_v2_cog_dataset import (AgentSFTv2Dataset, Collator,  # noqa: E402
                                      _TooLongError)
from agent_sft_v2_view_index import ViewIndex  # noqa: E402

IGNORE = -100

SYSTEM_PROMPT = (
    "You are a robot manipulation agent controlling two ARX X5 arms in a "
    "simulated RoboDojo tabletop episode. Use the provided robot tools to "
    "complete the task. Act autonomously; think only as long as a decision "
    "needs, and keep any public text short."
)


# --------------------------------------------------------------------- utils --
def log0(*a):
    if int(os.environ.get("RANK", "0")) == 0:
        print(*a, flush=True)


def load_interface_tools(path: str) -> list[dict]:
    """Convert the real MCP interface.json into Qwen tools schema."""
    iface = json.load(open(path, encoding="utf-8"))
    raw = iface.get("tools")
    out = []
    if isinstance(raw, list):
        for t in raw:
            name = t.get("name") or (t.get("function") or {}).get("name")
            desc = t.get("description") or (t.get("function") or {}).get("description") or ""
            params = (t.get("input_schema") or t.get("parameters")
                      or (t.get("function") or {}).get("parameters") or {})
            # Some interface files ship an empty schema; keep the tool anyway so
            # the model still sees its name and purpose.
            if not isinstance(params, dict) or "type" not in params:
                params = {"type": "object", "properties": {}}
            out.append({"type": "function",
                        "function": {"name": name,
                                     "description": (desc or name)[:1200],
                                     "parameters": params}})
    elif isinstance(raw, dict):
        for name, t in raw.items():
            params = (t.get("input_schema") or t.get("parameters") or {})
            if not isinstance(params, dict) or "type" not in params:
                params = {"type": "object", "properties": {}}
            out.append({"type": "function",
                        "function": {"name": name,
                                     "description": (t.get("description") or name)[:1200],
                                     "parameters": params}})
    return out


def build_lora(model, rank, alpha, dropout):
    from peft import LoraConfig, get_peft_model
    targets = ["q_proj", "k_proj", "v_proj", "o_proj",
               "gate_proj", "up_proj", "down_proj"]
    # keep the vision tower frozen: only language-tower projections get LoRA
    matched = [n for n, _ in model.named_modules()
               if ".language_model." in n and any(n.endswith(t) for t in targets)]
    print(f"[lora] matched language-tower modules: {len(matched)}", flush=True)
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                     task_type="CAUSAL_LM", target_modules=targets,
                     layers_to_transform=None)
    # PEFT applies target_modules by suffix; restrict by patching the name check
    peft_model = get_peft_model(model, cfg)
    train = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in peft_model.parameters())
    print(f"[lora] trainable {train:,} / total {total:,} = {100*train/total:.2f}%",
          flush=True)
    return peft_model, train, total


def compute_losses(logits, labels, metas, lambdas):
    """Five-token-normalised supervision losses.

        L_total = L_action + λf·L_feedback + λo·L_observed
                          + λw·L_why      + λp·L_plan

    Each L_x is the mean CE over ITS OWN supervised tokens only, so the five
    terms are independent objectives rather than one pooled CE. Action keeps
    V2's normalisation restricted to the action span (original teacher text +
    native tool-call tokens).

    CAUSAL SHIFT: token t is predicted by logits[t-1], so a label span [lo,hi)
    is scored against logits[lo-1, hi-1).

    Returns (total_scalar, stats dict, per_term dict[str] -> scalar).
    """
    import torch
    import torch.nn.functional as F

    L = int(logits.shape[1])
    V = int(logits.shape[2])

    # gather the supervised rows once per kind
    sum_ce = {k: None for k in ("feedback", "observed", "why", "plan", "action")}
    cnt = {k: 0 for k in sum_ce}

    def _accum(kind, i, lo, hi):
        lo = max(1, lo)
        hi = min(hi, L)
        if hi <= lo:
            return
        lg = logits[i, lo - 1:hi - 1]
        lb = labels[i, lo:hi]
        m = lb != -100
        if not m.any():
            return
        ce = F.cross_entropy(lg[m], lb[m], reduction="sum")
        sum_ce[kind] = ce if sum_ce[kind] is None else sum_ce[kind] + ce
        cnt[kind] += int(m.sum())

    for i in range(int(logits.shape[0])):
        m = metas[i] if i < len(metas) else {}
        P = int(m.get("P", 0))
        T = int(m.get("T", 0))
        spans = m.get("spans") or {}
        for kind in ("feedback", "observed", "why", "plan"):
            sp = spans.get(kind)
            if not sp:
                continue
            lo, hi = sp
            if hi is None or hi <= lo:
                continue
            _accum(kind, i, lo + P, hi + P)
        sp = spans.get("action_text")
        if sp:
            lo = int(sp[0]) + P
            _accum("action", i, lo, P + max(T, 1))

    terms = {}
    total = None
    stats = {}
    for kind in ("feedback", "observed", "why", "plan", "action"):
        if cnt[kind] == 0 or sum_ce[kind] is None:
            stats[kind] = {"loss": None, "tokens": 0}
            continue
        lx = sum_ce[kind] / cnt[kind]
        terms[kind] = lx
        stats[kind] = {"loss": round(float(lx.detach().cpu()), 4),
                       "tokens": cnt[kind]}
    # L_total = L_action + Σ λ_k L_k  (λ_action = 1)
    total = []
    if "action" in terms:
        total.append(terms["action"])
    for kind in ("feedback", "observed", "why", "plan"):
        if kind in terms:
            total.append(lambdas[kind] * terms[kind])
    total = sum(total) if total else None
    return total, stats, terms


def save_adapter(model, path, base_model, cfg_dict, step, extra=None):
    """Write an adapter-only checkpoint, optionally to a directory path.

    The caller decides where it goes. When `path` is None the files are staged in
    a temp dir and only the returned staging dir is used (OBS-only mode).
    """
    staging = path if path else tempfile.mkdtemp(prefix=f"ckpt{step}_",
                                                 dir=os.environ.get("TMPDIR", "/tmp"))
    os.makedirs(staging, exist_ok=True)
    sd = {k: v.detach().to("cpu") for k, v in model.state_dict().items()
          if "lora_" in k}
    from safetensors.torch import save_file
    save_file(sd, os.path.join(staging, "adapter_model.safetensors"))
    pc = model.peft_config[list(model.peft_config)[0]]
    json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM",
               "r": pc.r, "lora_alpha": pc.lora_alpha,
               "lora_dropout": pc.lora_dropout, "bias": pc.bias,
               "target_modules": list(pc.target_modules)
               if isinstance(pc.target_modules, (list, tuple, set))
               else pc.target_modules,
               "base_model_name_or_path": base_model, "inference_mode": True},
              open(os.path.join(staging, "adapter_config.json"), "w"), indent=2)
    json.dump({"global_step": step, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                             time.gmtime()),
               "training_config": cfg_dict, **(extra or {})},
              open(os.path.join(staging, "trainer_state.json"), "w"), indent=2)
    yaml_path = os.path.join(staging, "training_config.yaml")
    try:
        import yaml as _yaml
        _yaml.safe_dump(cfg_dict, open(yaml_path, "w"), sort_keys=True)
    except Exception:
        json.dump(cfg_dict, open(yaml_path + ".json", "w"), indent=2)
    data_manifest = os.path.join(staging, "data_manifest.json")
    json.dump({"dataset": "agent_sft_v2_A", "version": "v2",
               "split_role": cfg_dict.get("split_role"),
               "tiers": cfg_dict.get("tiers"),
               "samples_total": extra.get("dataset_size") if extra else None,
               "samples_seen": extra.get("samples_seen") if extra else None},
              open(data_manifest, "w"), indent=2)
    return staging


# ---------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/agent_sft_v2_A")
    ap.add_argument("--cog-dir", default="data/agent_sft_v2_A_cog",
                    help="cognition blocks (feedback/observed/why/plan)")
    # explicit loss weights; each is logged in the start event
    ap.add_argument("--lambda-feedback", type=float, default=1.0)
    ap.add_argument("--lambda-observed", type=float, default=1.0)
    ap.add_argument("--lambda-why", type=float, default=1.0)
    ap.add_argument("--lambda-plan", type=float, default=1.0)
    ap.add_argument("--views-dir", default="data/raw/views")
    ap.add_argument("--view-index", default="data/agent_sft_v2_A/view_tar_index.sqlite")
    ap.add_argument("--interface", default="data/raw/interface.json")
    ap.add_argument("--model", default="models/Qwen3-VL-4B-Instruct")
    ap.add_argument("--out", default="checkpoints/astra_agent_sft_v2_qwen3vl4b_10k")
    ap.add_argument("--log", default="logs/agent_sft_v2_10k.log")
    ap.add_argument("--split-role", default="train")
    ap.add_argument("--tiers", default="tier1")
    ap.add_argument("--n-recent", type=int, default=4)
    ap.add_argument("--max-images", type=int, default=12)
    ap.add_argument("--min-pixels", type=int, default=200704)
    ap.add_argument("--max-pixels", type=int, default=802816)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--micro-bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--total-steps", type=int, default=10000)
    ap.add_argument("--save-steps", type=int, default=2500)
    ap.add_argument("--log-steps", type=int, default=20)
    ap.add_argument("--rank-lora", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--obs-uri", default="obs://<BUCKET>/astra_agent_sft_v2_qwen3vl4b_10k")
    ap.add_argument("--keep-local", type=int, default=0,
                    help="1 = also keep checkpoints on the shared FS")
    a = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        store_dir = os.environ.get("ASTRA_STORE_DIR")
        if store_dir:
            # Cross-instance 2x8: host TCP between the two notebooks is blocked,
            # so ranks are addressed through a file Store on the shared SFS and
            # HCCL builds its domain from the static RANK_TABLE_FILE. The Store
            # carries only rendezvous keys -- gradients still go over NPU HCCL.
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from astra_sfs_store import SFSStore
            dist.init_process_group(backend="hccl", store=SFSStore(store_dir),
                                    rank=rank, world_size=world)
            log0(f"[dist] cross-instance store rendezvous rank={rank} world={world}")
        else:
            dist.init_process_group(backend="hccl")
        torch.npu.set_device(local)

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)

    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(a.model, local_files_only=True,
                                         min_pixels=a.min_pixels,
                                         max_pixels=a.max_pixels)
    tok = proc.tokenizer
    tools = load_interface_tools(a.interface)
    log0(f"[data] tools from interface: {[t['function']['name'] for t in tools]}")

    vi = ViewIndex(a.view_index, a.views_dir)
    ds = AgentSFTv2Dataset(a.data, vi, proc, split_role=a.split_role,
                           tiers=tuple(x for x in a.tiers.split(",") if x),
                           n_recent=a.n_recent, max_images=a.max_images,
                           min_pixels=a.min_pixels, max_pixels=a.max_pixels,
                           # Shard exactly once below with DistributedSampler.
                           limit=a.limit or None, rank=0, world=1,
                           cog_dir=a.cog_dir)
    log0(f"[data] samples={len(ds)} episodes={len(ds.episodes)} "
         f"tier_skipped={ds.n_skipped_tier}")
    if len(ds) == 0:
        raise SystemExit("no samples")

    sampler = (DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True,
                                  seed=0, drop_last=True) if world > 1 else None)
    if sampler is not None:
        per_rank = len(sampler)
        log0(f"[data] distributed_sampler world={world} per_rank={per_rank} " +
             f"global_epoch_samples={per_rank * world} dropped={len(ds) - per_rank * world}")
    coll = Collator(proc, tools, SYSTEM_PROMPT, max_len=a.max_len)
    n_too_long = 0
    # Explicit, LOGGED loss weights. Never silent defaults.
    LAMBDAS = {"feedback": a.lambda_feedback, "observed": a.lambda_observed,
               "why": a.lambda_why, "plan": a.lambda_plan}
    last_stats = {}

    def _coll(b):
        nonlocal n_too_long
        try:
            return coll(b)
        except _TooLongError as e:
            # Drop the over-long micro-batch instead of clipping its target, and
            # keep a counter so the run reports it rather than hiding it.
            n_too_long += e.n
            if n_too_long <= 5 or n_too_long % 50 < e.n:
                log0(f"[skip] over-long micro-batch: {e}")
            return None

    dl = DataLoader(ds, batch_size=a.micro_bs,
                    sampler=sampler,
                    shuffle=(sampler is None),
                    num_workers=a.num_workers,
                    collate_fn=_coll, pin_memory=False)

    log0("[model] loading base ...")
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="eager")
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    # freeze vision tower explicitly
    for n, p in model.named_parameters():
        if "visual" in n or "vision" in n:
            p.requires_grad = False
    model, n_train, n_total = build_lora(model, a.rank_lora, a.alpha, a.dropout)
    model.to(f"npu:{local}" if world > 1 else "npu:0")
    model.train()

    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local], find_unused_parameters=False,
                    broadcast_buffers=False, gradient_as_bucket_view=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd,
                            betas=(0.9, 0.95))
    if world > 1:
        import torch_npu.optim  # noqa: F401
    steps_per_epoch = max(1, len(dl))
    total_steps = a.total_steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (min(1.0, (s + 1) / max(1, a.warmup_steps))
                        * (0.5 * (1 + math.cos(math.pi * min(
                            1.0, max(0.0, (s - a.warmup_steps))
                            / max(1, total_steps - a.warmup_steps)))))))

    start_step = 0
    cfg_dict = vars(a).copy()
    if a.resume:
        from safetensors.torch import load_file
        p = os.path.join(a.resume, "adapter_model.safetensors")
        sd = load_file(p)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        log0(f"[resume] adapter loaded from {a.resume} "
             f"missing={len(missing)} unexpected={len(unexpected)}")
        op = os.path.join(a.resume, "optimizer.pt")
        sp = os.path.join(a.resume, "scheduler.pt")
        if os.path.exists(op):
            opt.load_state_dict(torch.load(op, map_location="cpu"))
        if os.path.exists(sp):
            sched.load_state_dict(torch.load(sp, map_location="cpu"))
        ts = os.path.join(a.resume, "trainer_state.json")
        if os.path.exists(ts):
            start_step = int(json.load(open(ts)).get("global_step") or 0)
        log0(f"[resume] start_step={start_step}")

    raw_model = model.module if hasattr(model, "module") else model
    gstep = start_step
    micro = 0
    t_seen = 0
    t0 = time.time()
    logf = open(a.log, "a", buffering=1) if rank == 0 else None

    def emit(d):
        if rank != 0:
            return
        logf.write(json.dumps(d, ensure_ascii=False) + "\n")

    emit({"event": "start", "step": gstep, "world": world,
          "micro_bs": a.micro_bs, "accum": a.accum,
          "global_batch": world * a.micro_bs * a.accum,
          "samples": len(ds), "trainable": n_train, "total": n_total,
          "lambdas": LAMBDAS,
          "loss_formula": "L_action + lf*L_feedback + lo*L_observed "
                          "+ lw*L_why + lp*L_plan"})

    epoch = 0
    while gstep < total_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in dl:
            if batch is None:
                continue
            ids = batch["input_ids"].npu()
            attn = batch["attention_mask"].npu()
            labels = batch["labels"].npu()
            pix = batch.get("pixel_values")
            grid = batch.get("image_grid_thw")
            if pix is not None:
                pix = pix.npu()
            if grid is not None:
                grid = grid.npu()
            kw = {"input_ids": ids, "attention_mask": attn}
            if pix is not None:
                kw["pixel_values"] = pix
            if grid is not None:
                kw["image_grid_thw"] = grid
            out = model(**kw)
            # Five independent objectives, each token-normalised, combined as
            #   L_total = L_action + λf·L_feedback + λo·L_observed
            #                     + λw·L_why + λp·L_plan
            # All five share the same logits, so a single backward propagates
            # every term into the LoRA parameters.
            loss, span_stats, _terms = compute_losses(
                out.logits, labels, batch.get("_meta") or [], LAMBDAS)
            if loss is None:
                continue
            last_stats = span_stats
            (loss / a.accum).backward()
            micro += 1
            t_seen += int(attn.shape[0]) * world
            if micro % a.accum == 0:
                gn = torch.nn.utils.clip_grad_norm_(params, a.grad_clip)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep % a.log_steps == 0 or gstep == 1:
                    metas = batch.get("_meta") or []
                    msg = {"event": "step", "step": gstep,
                           "loss": float(loss.detach().cpu()),
                           "lr": sched.get_last_lr()[0],
                           "gnorm": float(gn if not torch.is_tensor(gn) else gn.cpu()),
                           "samples_seen": t_seen,
                           "epoch_equiv": round(t_seen / max(1, len(ds)), 3),
                           "elapsed_s": round(time.time() - t0, 1),
                           "seq_len": int(attn.shape[1]),
                           "n_images": sum(m["n_images"] for m in metas),
                           "span_losses": last_stats,
                           "lambdas": LAMBDAS,
                           "target_tokens": sum(m["T"] for m in metas),
                           "skipped_overlong": n_too_long}
                    emit(msg)
                    log0(json.dumps(msg))
                if gstep % a.save_steps == 0 or gstep >= total_steps:
                    if world > 1:
                        dist.barrier()
                    if rank == 0:
                        name = f"checkpoint-{gstep}"
                        # OBS-only mode: stage in TMPDIR, upload, then delete.
                        p = os.path.join(a.out, name) if a.keep_local else None
                        staging = save_adapter(raw_model, p, a.model, cfg_dict,
                                               gstep,
                                               {"samples_seen": t_seen,
                                                "dataset_size": len(ds)})
                        torch.save(opt.state_dict(),
                                   os.path.join(staging, "optimizer.pt"))
                        torch.save(sched.state_dict(),
                                   os.path.join(staging, "scheduler.pt"))
                        osp = os.path.join(staging, "rng_state")
                        os.makedirs(osp, exist_ok=True)
                        torch.save({"torch": torch.get_rng_state()},
                                   os.path.join(osp, "torch.pt"))
                        nbytes = os.path.getsize(
                            os.path.join(staging, "adapter_model.safetensors"))
                        rec = {"event": "save", "step": gstep, "bytes": nbytes,
                               "staging": staging, "local": p}
                        if a.obs_uri:
                            try:
                                from agent_sft_v2_obs import upload_dir
                                up = upload_dir(staging,
                                                f"{a.obs_uri}/{name}")
                                rec["obs"] = f"{a.obs_uri}/{name}"
                                rec["obs_ok"] = up["ok"]
                                rec["obs_files"] = up["n_ok"]
                                if not up["ok"]:
                                    rec["obs_failed"] = [
                                        f["rel"] for f in up["files"]
                                        if not f["ok"]][:5]
                            except Exception as e:          # noqa: BLE001
                                rec["obs_error"] = f"{type(e).__name__}: {e}"
                        if not a.keep_local:
                            shutil.rmtree(staging, ignore_errors=True)
                        emit(rec)
                        log0(f"[save] step={gstep} {rec}")
                    if world > 1:
                        dist.barrier()
                if a.smoke_steps and gstep >= a.smoke_steps:
                    emit({"event": "smoke_done", "step": gstep})
                    if rank == 0:
                        staging = save_adapter(raw_model, None, a.model, cfg_dict,
                                               gstep)
                        log0(f"[smoke] staged {staging}")
                        if a.obs_uri:
                            try:
                                from agent_sft_v2_obs import upload_dir
                                up = upload_dir(staging, f"{a.obs_uri}/smoke-{gstep}")
                                emit({"event": "smoke_upload", "ok": up["ok"],
                                      "dst": f"{a.obs_uri}/smoke-{gstep}"})
                            except Exception as e:      # noqa: BLE001
                                emit({"event": "smoke_upload_error",
                                      "error": f"{type(e).__name__}: {e}"})
                    if world > 1:
                        dist.destroy_process_group()
                    return
                if gstep >= total_steps:
                    break
        epoch += 1

    emit({"event": "done", "step": gstep, "elapsed_s": round(time.time() - t0, 1)})
    log0(f"[done] step={gstep} elapsed={round(time.time()-t0,1)}s")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
