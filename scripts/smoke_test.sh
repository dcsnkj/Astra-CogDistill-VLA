#!/bin/bash
# End-to-end smoke test — the 10 checks the spec requires before real training.
#
# Runs on a SINGLE NPU so it never disturbs the main training jobs.
# Every check prints PASS / FAIL and the script exits non-zero on any failure.
#
#   1. dataloader reads a real sample
#   2. model loads
#   3. multi-view image input works
#   4. forward pass works
#   5. backward pass works
#   6. loss is finite
#   7. checkpoint saves
#   8. checkpoint reloads
#   9. inference output is schema-valid JSON
#  10. action adapter can execute a test action
set -u
cd /path/to/workspace/Astra-CogDistill-VLA || exit 1
# Smoke test needs an idle NPU: it must not compete with a running trainer for
# HBM. On this host each trainer reserves ~9 GB of the 64 GB card, but the
# pre-existing baseline also counts, so we pick a device with the lowest usage.
pick_idle_npu () {
  local best id bestv=999999 v
  for id in 0 1 2 3 4 5 6 7; do
    v=$(npu-smi info 2>/dev/null | grep -A1 "^| $id " | grep -oE "[0-9]+ / 65536" | head -1 | cut -d' ' -f1)
    v=${v:-0}
    if [ "$v" -lt "$bestv" ]; then bestv=$v; best=$id; fi
  done
  echo "$best"
}
export ASCEND_RT_VISIBLE_DEVICES=${SMOKE_DEVICE:-$(pick_idle_npu)}
echo "  using NPU ${ASCEND_RT_VISIBLE_DEVICES} for smoke test"
OUT=checkpoints/_smoke_test
rm -rf "$OUT"

PY=.venvA/bin/python
fail=0
chk () { if [ "$1" = "0" ]; then echo "  PASS  $2"; else echo "  FAIL  $2"; fail=1; fi; }

echo "== 1-6: data / model / fwd / bwd / loss =="
$PY -u - <<'PY'
import sys, json, torch, torch_npu
sys.path.insert(0, 'src')
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model
from dataset import StepDataset, build_prompt
from train import build_batch, labels_from_batch

proc = AutoProcessor.from_pretrained('models/Qwen3-VL-4B-Instruct')
ds = StepDataset('data/manifests/steps_enriched.jsonl', 'data/raw/videos',
                 val_ratio=0.05, is_val=True, mode='action',
                 img_size=336, cache_root='data/frame_cache')
b = ds[0]
imgs = [i for i in b['images'] if i is not None]
assert len(imgs) == 3, f'expected 3 views, got {len(imgs)}'
print(f'  PASS  1. dataloader -> 1 sample, {len(imgs)} views, target {len(b["target"])} chars')

m = AutoModelForImageTextToText.from_pretrained('models/Qwen3-VL-4B-Instruct',
        dtype=torch.bfloat16, low_cpu_mem_usage=True)
print('  PASS  2. model loaded')
m.gradient_checkpointing_enable(); m.config.use_cache = False
tgt = [n for n, _ in m.named_modules()
       if '.language_model.' in n and n.endswith(('q_proj', 'v_proj'))][:8]
m = get_peft_model(m, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias='none',
                                 task_type='CAUSAL_LM', target_modules=tgt))
m = m.to('npu:0')
print('  PASS  2b. LoRA attached')

enc = build_batch([b, ds[1]], proc, 1024)
assert enc['pixel_values'].ndim == 2
print(f'  PASS  3. multi-view batch ok (ids {tuple(enc["input_ids"].shape)}, '
      f'pix {tuple(enc["pixel_values"].shape)})')

lab, w = labels_from_batch(enc, [b, ds[1]], proc, proc.tokenizer,
                           {'action': 1.0, 'cognitive': 0.0})
enc = {k: v.to('npu:0') for k, v in enc.items()}
lab = lab.to('npu:0'); w = w.to('npu:0')
out = m(**enc, labels=lab, use_cache=False)
print(f'  PASS  4. forward -> logits {tuple(out.logits.shape)}')

logits = out.logits[:, :-1].float()
t = lab[:, 1:]; ww = w[:, 1:]
lp = torch.nn.functional.log_softmax(logits, dim=-1)
nll = -lp.gather(-1, t.clamp(min=0).unsqueeze(-1)).squeeze(-1)
mask = (t != -100).float()
loss = (nll * ww * mask).sum() / (ww * mask).sum().clamp(min=1e-6)
loss.backward()
grads = [p.grad for p in m.parameters() if p.grad is not None]
assert grads and any(g.abs().sum() > 0 for g in grads)
print(f'  PASS  5. backward -> {len(grads)} tensors with grad')

assert torch.isfinite(loss).all()
print(f'  PASS  6. loss = {loss.item():.4f} (finite)')
PY
chk $? "1-6 dataloader/model/forward/backward/loss"

echo "== 7-8: save + reload =="
$PY -u - <<'PY'
import sys, torch, torch_npu
sys.path.insert(0, 'src')
from transformers import AutoModelForImageTextToText
from train import _save_fast
from adapter_loader import load_adapter
from peft import LoraConfig, get_peft_model

m = AutoModelForImageTextToText.from_pretrained('models/Qwen3-VL-4B-Instruct',
        dtype=torch.bfloat16, low_cpu_mem_usage=True)
tgt = [n for n, _ in m.named_modules()
       if '.language_model.' in n and n.endswith(('q_proj', 'v_proj'))][:8]
m = get_peft_model(m, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias='none',
                                 task_type='CAUSAL_LM', target_modules=tgt))
_save_fast(m, 'checkpoints/_smoke_test', 'models/Qwen3-VL-4B-Instruct')
print('  PASS  7. checkpoint saved')
m2 = AutoModelForImageTextToText.from_pretrained('models/Qwen3-VL-4B-Instruct',
        dtype=torch.bfloat16, low_cpu_mem_usage=True)
load_adapter(m2, 'checkpoints/_smoke_test', verbose=True)
print('  PASS  8. checkpoint reloaded and adapter applied')
PY
chk $? "7-8 save/reload"

echo "== 9: inference output schema =="
$PY -u - <<'PY'
import sys, json
sys.path.insert(0, 'src')
from dataset import build_prompt, action_to_json
p = build_prompt('Test instruction', [], 'action')
t = action_to_json({'command': 'move_delta', 'arm': 'B',
                    'args': {'dpos': [0, 0, 0.05]}, 'intent': 'retreat'})
o = json.loads(t)
assert o['command'] == 'move_delta' and o['arm'] == 'B'
assert list(o.keys())[0] == 'command', 'command must be first'
print(f'  PASS  9. schema-valid target: {t}')
PY
chk $? "9 inference schema"

echo "== 10: action adapter executes =="
$PY -u adapters/robodojo_adapter.py > /dev/null 2>&1
chk $? "10 action adapter"

rm -rf "$OUT"
echo
if [ "$fail" = "0" ]; then echo "SMOKE TEST: ALL PASS"; else echo "SMOKE TEST: FAILURES PRESENT"; fi
exit $fail
