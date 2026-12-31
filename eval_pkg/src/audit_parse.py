import sys,glob,os,collections,json
sys.path.insert(0,'src')
from trace_parser import parse_trace
from action_parser import parse_run_steps
tot=0; ok=0; cmdc=collections.Counter(); intc=collections.Counter()
runc=0; steptxt=0; nsub=0
for f in sorted(glob.glob('data/raw/traces/*.jsonl.gz')):
    eid=os.path.basename(f).replace('.jsonl.gz','')
    try: recs=parse_trace(f,eid)
    except Exception: continue
    for r in recs:
        if r['tool']=='run':
            runc+=1
            acts=parse_run_steps((r.get('arguments') or {}).get('steps') or [])
            for a in acts:
                tot+=1
                if a.get('parsed'):
                    ok+=1; cmdc[a['command']]+=1
                    if a.get('intent'): intc[a['intent']]+=1
                elif a.get('measure'):
                    cmdc['measure']+=1
        elif r['tool']=='step':
            steptxt+=1
print(f'run calls {runc}, step calls {steptxt}')
print(f'parsed arm-actions {ok}/{tot} = {ok/max(1,tot)*100:.2f}%')
print('command distribution:',dict(cmdc.most_common(10)))
print('intent distribution :',dict(intc.most_common(10)))
json.dump({'run_calls':runc,'step_calls':steptxt,'parsed':ok,'total':tot,
           'commands':dict(cmdc),'intents':dict(intc)},
          open('reports/parse_audit.json','w'),indent=2)
print('[ok] reports/parse_audit.json')
