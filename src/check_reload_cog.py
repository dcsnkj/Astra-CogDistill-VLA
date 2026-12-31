#!/usr/bin/env python3
"""Reload the 8-card smoke checkpoint and prove the adapter is usable."""
import json
import os

P = "/home/ma-user/work/liwenhao/<WORKSPACE_ID>/Astra-CogDistill-VLA"
if not os.path.isdir(P):
    P = "/path/to/workspace/Astra-CogDistill-VLA"

# run dir lives next to the project: <work>/liwenhao/<WORKSPACE_ID>/work_20261117
ROOT = os.path.abspath(os.path.join(P, "..", "..", "work_20261117"))
if not os.path.isdir(ROOT):
    ROOT = os.path.abspath(os.path.join(P, "..", "work_20261117"))
CKPT = os.environ.get("CKPT", os.path.join(
    ROOT, "astra_agent_sft_v2_cog_8gpu", "checkpoints", "checkpoint-8"))

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModelForImageTextToText  # noqa: E402

print("checkpoint:", CKPT)
assert os.path.isdir(CKPT), f"checkpoint dir missing: {CKPT}"
sd = load_file(os.path.join(CKPT, "adapter_model.safetensors"))
nz = sum(1 for v in sd.values() if float(v.abs().max()) > 0)
print(f"adapter tensors={len(sd)} non_zero={nz} "
      f"max_abs={max(float(v.abs().max()) for v in sd.values()):.3e}")

ts = json.load(open(os.path.join(CKPT, "trainer_state.json")))
print("trainer_state global_step:", ts.get("global_step"))
cfg = ts.get("training_config") or {}
print("lambdas from checkpoint config:",
      {k: cfg.get(k) for k in ("lambda_feedback", "lambda_observed",
                               "lambda_why", "lambda_plan")})

torch.npu.set_device(0)
base = AutoModelForImageTextToText.from_pretrained(
    os.path.join(P, "models/Qwen3-VL-4B-Instruct"), local_files_only=True,
    dtype=torch.bfloat16, attn_implementation="eager")
m = PeftModel.from_pretrained(base, CKPT, is_trainable=False)
m.to("npu:0").eval()
print("RELOAD OK: adapter attached")

ids = torch.randint(0, 1000, (1, 32)).npu()
with torch.no_grad():
    out = m(input_ids=ids)
print("forward OK, logits:", tuple(out.logits.shape))
print("RELOAD VERDICT: PASS")
