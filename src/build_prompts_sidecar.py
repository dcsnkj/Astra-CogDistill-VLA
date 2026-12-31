"""Sidecar: the teacher's full rollout prompt per distinct text (317) + mapping.

The aap release table carries `prompt_text` (the exact PROMPT.md the teacher was
given). Training that replicates the rollout interface needs it; storing 1,049
copies would bloat episodes.jsonl, so episodes keep `prompt_text_sha8` and this
sidecar holds each distinct text once, indexed by that sha8.
"""
import glob, hashlib, json, os
import pandas as pd

AAP = "/path/to/workspace/agent_fastwam_recovery_6h/data_probe/aap/shards"
SPL = "/path/to/workspace/agent_fastwam_recovery_6h/splits/robodojo_split.parquet"
OUT = "/path/to/workspace/Astra-CogDistill-VLA/data/agent_sft_v2_A/prompts.jsonl"

df = pd.concat([pd.read_parquet(f, columns=["episode_id", "prompt_text"])
                for f in sorted(glob.glob(os.path.join(AAP, "*.parquet")))], ignore_index=True)
split = pd.read_parquet(SPL)
a_ids = {e for e, s in zip(split.episode_id, split.split) if s == "A"}
df = df[df.episode_id.isin(a_ids)]

texts = {}
for pt in df.prompt_text:
    if isinstance(pt, str) and pt:
        h = hashlib.sha256(pt.encode("utf-8")).hexdigest()[:8]
        texts.setdefault(h, pt)
missing = int(df.prompt_text.isna().sum() + sum(1 for p in df.prompt_text
                                                if isinstance(p, str) and not p))
with open(OUT, "w", encoding="utf-8") as fh:
    for h, t in sorted(texts.items()):
        fh.write(json.dumps({"prompt_sha8": h, "chars": len(t), "prompt_text": t},
                            ensure_ascii=False) + "\n")
print("distinct prompts:", len(texts), "| A episodes:", len(df),
      "| episodes missing prompt_text:", missing)
