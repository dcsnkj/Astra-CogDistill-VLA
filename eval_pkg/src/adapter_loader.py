#!/usr/bin/env python3
"""Load a LoRA adapter without relying on PEFT's from_pretrained.

PEFT 0.14 with transformers 4.57 resets `lora_B` to zero during
`PeftModel.from_pretrained` (verified: file B is non-zero, module B reads 0.0,
and logits are bit-identical to the base model). We therefore attach the adapter
manually:

  1. build the PeftModel to get the LoRA modules in place,
  2. overwrite every lora_A / lora_B tensor straight from the safetensors file,
  3. assert that the resulting logits actually differ from the base model.

If the assertion fails the function raises instead of silently returning base
behaviour — a checkpoint that does not change the output must never be reported
as a trained model.
"""
from __future__ import annotations
import os
import torch
from safetensors.torch import load_file
from peft import PeftModel


def load_adapter(base_model, adapter_dir: str, verbose: bool = True):
    from peft import PeftConfig
    cfg = PeftConfig.from_pretrained(adapter_dir)
    peft_model = PeftModel(base_model, cfg)

    path = os.path.join(adapter_dir, "adapter_model.safetensors")
    sd = load_file(path)

    # map the checkpoint keys onto the live module tree
    live = dict(peft_model.named_parameters())
    applied, missing = 0, []
    for k, v in sd.items():
        if k in live:
            with torch.no_grad():
                live[k].copy_(v.to(live[k].dtype))
            applied += 1
        else:
            missing.append(k)

    if verbose:
        bs = [float(p.abs().max()) for n, p in peft_model.named_parameters()
              if "lora_B" in n]
        print(f"[adapter] applied {applied} tensors, missing {len(missing)}; "
              f"lora_B max={max(bs) if bs else 0:.6f}", flush=True)
    if missing:
        raise RuntimeError(f"adapter keys not matched: {missing[:3]}")
    return peft_model


def assert_effective(base_model, peft_model, batch, tol: float = 1e-4):
    """Fail loudly when the adapter does not move the logits.

    IMPORTANT: `PeftModel(base, cfg)` injects the LoRA layers into `base`'s
    submodules *in place*, so `base_model` and `peft_model` are then the same
    module tree — calling both gives a bit-identical logits pair and a bogus
    max|diff| of exactly 0.0. The base reference must therefore be taken by
    disabling the adapter on the live model, not by re-calling the (mutated)
    base object.
    """
    with torch.no_grad():
        if hasattr(peft_model, "disable_adapter"):
            with peft_model.disable_adapter():
                l0 = peft_model(**batch).logits[0, -1].float()
        else:
            l0 = base_model(**batch).logits[0, -1].float()
        l1 = peft_model(**batch).logits[0, -1].float()
    d = float((l0 - l1).abs().max())
    print(f"[adapter] logit max|diff| = {d:.6f}", flush=True)
    if d < tol:
        raise RuntimeError(
            "adapter produced no change in logits — refusing to evaluate a "
            "model that is effectively the base checkpoint")
    return d
