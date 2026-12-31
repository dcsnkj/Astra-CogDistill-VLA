"""Render one real multi-turn episode through the actual Qwen3-VL chat template.

Proves the v2 turn structure maps losslessly onto the deployed model's input
format: user(image+instruction) -> assistant(tool_call text) -> tool(result)
-> assistant(tool_call text) -> ... with the tool result as a tool-role message.
No training, no checkpoint writes: template rendering only.
"""
import json, sys

P = "/path/to/workspace/Astra-CogDistill-VLA"
DATA = P + "/data/agent_sft_v2_A"

from transformers import AutoProcessor
proc = AutoProcessor.from_pretrained(P + "/models/Qwen3-VL-4B-Instruct")

# pick a preview episode, build 4 turns of the real conversation
rec = json.loads(open(DATA + "/samples_preview.jsonl", encoding="utf-8").readline())
ep_id = rec["episode_id"]
turns = [json.loads(l) for l in open(DATA + "/turns.jsonl", encoding="utf-8")
         if json.loads(l)["episode_id"] == ep_id][:4]
instr = None
with open(DATA + "/episodes.jsonl", encoding="utf-8") as fh:
    for line in fh:
        e = json.loads(line)
        if e["episode_id"] == ep_id:
            instr = e.get("instruction") or ""
            break

msgs = [{"role": "system", "content": [{"type": "text", "text":
         "You are a robot manipulation agent. Use the provided tools."}]}]
instr_text = instr
first_user_imgs = turns[0]["observation"]["images"]
content = [{"type": "image"} for _ in first_user_imgs]
content.append({"type": "text", "text": "Task: " + instr_text})
msgs.append({"role": "user", "content": content})

def tc_text(calls):
    lines = []
    for c in calls:
        lines.append(json.dumps({"name": c["name"], "arguments": c["arguments"]},
                                ensure_ascii=False))
    return "\n".join(lines)

def tool_text(te):
    parts = []
    for r in te.get("raw_results") or []:
        for t in r.get("result_texts") or []:
            parts.append(t)
        for k in r.get("image_keys") or []:
            parts.append("<image %s>" % k)
    return "\n".join(parts)

for t in turns:
    ao = t["assistant_output"]
    msgs.append({"role": "assistant", "content": [{"type": "text",
                 "text": tc_text(ao["tool_calls"] or []) if ao["tool_calls"]
                          else (ao.get("text") or "")}]})
    if t.get("tool_execution"):
        n_img = sum(len(r.get("image_keys") or []) for r in t["tool_execution"]["raw_results"])
        c = [{"type": "image"} for _ in range(n_img)]
        c.append({"type": "text", "text": tool_text(t["tool_execution"])})
        msgs.append({"role": "tool", "content": c})

text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print("episode:", ep_id, "turns:", len(turns))
print("roles:", [m["role"] for m in msgs])
print("rendered chars:", len(text))
print("has tool-role blocks:", text.count("tool"))
print("--- first 600 chars ---")
print(text[:600])
print("--- last 400 chars ---")
print(text[-400:])
# verify the assistant tool_call text appears verbatim inside the render
probe = tc_text(turns[0]["assistant_output"]["tool_calls"])[:60]
print("assistant turn0 verbatim present:", probe[:40] in text)
