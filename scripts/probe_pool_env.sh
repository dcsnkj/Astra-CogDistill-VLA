#!/usr/bin/env bash
# Pool environment probe: does the pool image have torch+torch_npu+transformers+peft
# that can load Qwen3-VL-4B, run one forward/backward on NPU, and write to the 30T SFS?
# Runs on a single node (1x8 or 1x1). Prints a PASS/FAIL verdict we can read later.
set -Eeuo pipefail
umask 027
PROJ=/path/to/workspace/Astra-CogDistill-VLA
OUT=/path/to/workspace/work_20261117/pool_env_probe
mkdir -p "$OUT"
exec > >(tee -a "$OUT/probe_${VC_TASK_INDEX:-0}.log") 2>&1

export TMPDIR=$(mktemp -d /tmp/probe.XXXXXXXX)
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u

echo "== probe on $(hostname) task=${VC_TASK_INDEX:-0} =="
echo "user=$(whoami)"; id
echo "--- mounts"
timeout 30 findmnt -T /mnt/sfs-turbo-wangfei -o SOURCE,TARGET,FSTYPE,OPTIONS || echo "30T mount missing"
timeout 30 df -h /mnt/sfs-turbo-wangfei || true
echo "--- 30T writability"
if timeout 30 mkdir -p "$OUT/wtest" && timeout 30 touch "$OUT/wtest/ok"; then
  echo "30T WRITABLE"; rm -rf "$OUT/wtest"
else
  echo "30T NOT WRITABLE"
fi
echo "--- npu"
npu-smi info | head -12 || true

echo "--- interpreters"
for py in "$PROJ/.venvA/bin/python" \
          /home/ma-user/anaconda3/envs/PyTorch-2.7.1/bin/python \
          "$(command -v python3)"; do
  [ -x "$py" ] || { echo "MISSING $py"; continue; }
  echo "== $py"
  "$py" - <<'PY' || echo "   ^ import failed"
import sys
print("   python", sys.version.split()[0])
for m in ("torch","torch_npu","transformers","peft","safetensors","PIL","moxing"):
    try:
        mod=__import__(m); print("   ",m, getattr(mod,"__version__","?"))
    except Exception as e:
        print("   ",m,"MISSING", type(e).__name__)
PY
done

PY="$PROJ/.venvA/bin/python"
[ -x "$PY" ] || PY=/home/ma-user/anaconda3/envs/PyTorch-2.7.1/bin/python

echo "--- model load + 1 fwd/bwd on NPU"
cd "$PROJ"
"$PY" - <<'PY' || echo "MODEL_PROBE_FAILED"
import os, torch, torch_npu, time
from transformers import AutoProcessor, AutoModelForImageTextToText
M="models/Qwen3-VL-4B-Instruct"
proc=AutoProcessor.from_pretrained(M, local_files_only=True)
tok=proc.tokenizer
tools=[{"type":"function","function":{"name":"run","description":"runs steps",
  "parameters":{"type":"object","properties":{"steps":{"type":"array","items":{"type":"string"}}},
  "required":["steps"]}}}]
msgs=[{"role":"system","content":"You are a robot agent."},
      {"role":"user","content":[{"type":"text","text":"Task: move."}]}]
prefix=proc.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)
tgt='<tool_call>\n{"name": "run", "arguments": {"steps": ["L ee 0,0,.1 obs"]}}\n</tool_call><|im_end|>\n'
ids=tok(prefix+tgt, return_tensors="pt")["input_ids"]
P=len(tok(prefix)["input_ids"])
lab=torch.full_like(ids,-100); lab[0,P:]=ids[0,P:]
print("seq",ids.shape[1],"supervised",int((lab!=-100).sum()))
t0=time.time()
m=AutoModelForImageTextToText.from_pretrained(M, local_files_only=True,
    dtype=torch.bfloat16, attn_implementation="eager")
print("load_s",round(time.time()-t0,1))
m.config.use_cache=False; m.enable_input_require_grads(); m.gradient_checkpointing_enable()
for n,p in m.named_parameters():
    if "visual" in n or "vision" in n: p.requires_grad=False
from peft import LoraConfig, get_peft_model
cfg=LoraConfig(r=32,lora_alpha=64,lora_dropout=0.05,bias="none",task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
m=get_peft_model(m,cfg); m.to("npu:0"); m.train()
n_tr=sum(p.numel() for p in m.parameters() if p.requires_grad)
print("trainable",n_tr)
out=m(input_ids=ids.npu(), labels=lab.npu())
loss=out.loss; loss.backward()
nz=sum(1 for n,p in m.named_parameters() if p.requires_grad and p.grad is not None and p.grad.abs().sum()>0)
print("loss",float(loss),"finite",bool(torch.isfinite(loss)),"lora_grad_nonzero",nz)
print("MODEL_PROBE_PASS" if torch.isfinite(loss) and nz>0 else "MODEL_PROBE_FAIL")
PY

echo "--- obs upload probe"
"$PY" - <<'PY' || echo "OBS_PROBE_FAILED"
import os, time
os.environ.setdefault("MA_MOUNT_PATH","/tmp"); os.environ.setdefault("MOX_OBS_CLIENT_LOG","0")
p="/tmp/obs_probe_%d.txt"%int(time.time())
open(p,"w").write("astra obs probe %s"%time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
try:
    import moxing as mox
    dst="obs://<BUCKET>/astra_agent_sft_v2_qwen3vl4b_10k/_probe/"+os.path.basename(p)
    mox.file.copy(p,dst)
    print("OBS_PROBE_PASS",dst,"size",mox.file.getsize(dst))
except Exception as e:
    print("OBS_PROBE_FAIL",type(e).__name__,e)
PY

echo "PROBE_DONE"
