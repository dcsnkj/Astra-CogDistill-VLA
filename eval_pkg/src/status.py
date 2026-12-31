import json,os,time,sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def scan(mode):
    out={"mode":mode,"shards":[]}
    for d in range(8):
        p=os.path.join(ROOT,'logs',f'{mode}_d{d}.log')
        if not os.path.exists(p): continue
        start=None;last=None
        for line in open(p):
            line=line.strip()
            if not line.startswith('{'): continue
            try: j=json.loads(line)
            except: continue
            if j.get('event')=='start': start=j
            if 'step' in j: last=j
            if j.get('event')=='done': last={**last,'done':True} if last else {'done':True}
        out['shards'].append({"device":d,"log":f"logs/{mode}_d{d}.log",
                              "n_train":start.get('n_train') if start else None,
                              "total_steps":start.get('total_steps') if start else None,
                              "step":last.get('step') if last else 0,
                              "loss":last.get('loss') if last else None,
                              "elapsed_s":last.get('elapsed_s') if last else None,
                              "done":bool(last and last.get('done'))})
    return out
ck=[]
for base in ('checkpoints/qwen35_action_sft','checkpoints/qwen35_astra_cogdistill'):
    for r,ds,fs in os.walk(os.path.join(ROOT,base)):
        if 'adapter_model.safetensors' in fs:
            ck.append(os.path.relpath(os.path.join(r,'adapter_model.safetensors'),ROOT))
res={"generated_at":time.strftime("%Y-%m-%dT%H:%M:%S"),
     "action":scan('action'),"cognitive":scan('cognitive'),
     "checkpoints":sorted(ck)}
json.dump(res,open(os.path.join(ROOT,'reports','training_status.json'),'w'),indent=2)
for m in ('action','cognitive'):
    s=res[m]['shards']
    print(f"[{m}] shards={len(s)} steps={[x['step'] for x in s]} "
          f"loss={[round(x['loss'],3) if x['loss'] else None for x in s]}")
print('checkpoints:',len(res['checkpoints']))
