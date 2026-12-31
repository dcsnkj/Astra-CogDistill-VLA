#!/usr/bin/env bash
# Verify the smoke checkpoint really contains trained LoRA weights, and check the
# sequence-length distribution that drives step time.
set -u
P=/path/to/workspace/Astra-CogDistill-VLA
PY="$P/.venvA/bin/python"
cd "$P" || exit 9

echo "=== smoke logs / ckpt ==="
ls -laR /tmp/smokerun 2>/dev/null | head -30

echo "=== LoRA weights non-zero? ==="
"$PY" - <<'PY'
import glob, os
try:
    from safetensors.torch import load_file
except Exception as e:
    print("no safetensors:", e); raise SystemExit
for p in sorted(glob.glob("/tmp/smokerun/checkpoints/**/*.safetensors", recursive=True)):
    sd = load_file(p)
    tot = sum(v.numel() for v in sd.values())
    nz = sum(int((v != 0).any()) for v in sd.values())
    import torch
    mx = max(float(v.abs().max()) for v in sd.values())
    print(os.path.basename(os.path.dirname(p)), "tensors", len(sd), "elems", tot,
          "nonzero_tensors", nz, "max_abs", round(mx, 6))
PY

echo "=== seq_len distribution probe (no model) ==="
"$PY" - <<'PY'
import json, os, sys, statistics
sys.path.insert(0, "src")
from transformers import AutoProcessor
from agent_sft_v2_dataset import AgentSFTv2Dataset, Collator
from agent_sft_v2_view_index import ViewIndex
from agent_sft_v2_train import SYSTEM_PROMPT, load_interface_tools
proc = AutoProcessor.from_pretrained("models/Qwen3-VL-4B-Instruct", local_files_only=True)
tools = load_interface_tools("data/raw/interface.json")
vi = ViewIndex("data/agent_sft_v2_A/view_tar_index.sqlite", "data/raw/views")
ds = AgentSFTv2Dataset("data/agent_sft_v2_A", vi, proc, split_role="train",
                       tiers=("tier1",), limit=60)
coll = Collator(proc, tools, SYSTEM_PROMPT, max_len=8192)
lens = []
for i in range(len(ds)):
    s = ds[i]
    full, P_, T_, nimg = coll._encode_one(s)
    lens.append(int(full.shape[0]))
lens.sort()
print("n", len(lens), "min", lens[0], "p50", lens[len(lens)//2],
      "p90", lens[int(len(lens)*0.9)], "max", lens[-1])
PY
