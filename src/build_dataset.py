"""Materialise step-level samples for every episode, split by the user's A/B halves."""
import glob, json, os, sys, collections
import pandas as pd
sys.path.insert(0,'src')
from trace_parser import parse_trace
from action_parser import parse_run_steps
from label_builder import build_labels

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS=os.path.join(ROOT,'..','agent_fastwam_recovery_6h','splits')
RAW=os.path.join(ROOT,'data','raw')
OUT=os.path.join(ROOT,'data')

def main():
    split=pd.read_parquet(os.path.join(SPLITS,'robodojo_split.parquet'))
    smap=dict(zip(split.episode_id,split.split))
    meta=pd.read_parquet(os.path.join(SPLITS,'robodojo_split.parquet'))
    minfo={r.episode_id:r for r in meta.itertuples()}

    rows=[]
    stats=collections.Counter()
    for f in sorted(glob.glob(os.path.join(RAW,'traces','*.jsonl.gz'))):
        eid=os.path.basename(f).replace('.jsonl.gz','')
        sp=smap.get(eid)
        if sp is None: continue
        try:
            recs=parse_trace(f,eid)
        except Exception:
            stats['parse_fail']+=1; continue
        ab={}
        for r in recs:
            if r['tool']=='run':
                ab[r['step']]=parse_run_steps((r.get('arguments') or {}).get('steps') or [])
            elif r['tool']=='step':
                ab[r['step']]=parse_run_steps([(r.get('arguments') or {}).get('actions') or {}])
        samples=build_labels(eid,recs,ab)
        m=minfo.get(eid)
        for s in samples:
            s['split']=sp
            s['task']=getattr(m,'task',None)
            s['category']=getattr(m,'category',None)
            s['outcome']=getattr(m,'outcome',None)
            s['score']=float(getattr(m,'score',0) or 0)
            s['instruction']=None
            rows.append(s)
        stats['episodes']+=1
    print('episodes parsed',stats['episodes'],'samples',len(rows))
    df=pd.DataFrame(rows)
    df['instruction']=[None]*len(df)
    print('split counts:',dict(df.split.value_counts()))
    print('supervised:',int(df.supervise.sum()))
    os.makedirs(os.path.join(OUT,'manifests'),exist_ok=True)
    # nested dicts (history_actions / cognition / action) do not survive parquet;
    # JSONL keeps every field exactly and stays traceable by episode_id + step.
    out_jsonl = os.path.join(OUT,'manifests','steps_all.jsonl')
    with open(out_jsonl,'w') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False)+'\n')
    print('[ok]', out_jsonl, os.path.getsize(out_jsonl), 'bytes')
    ph=collections.Counter(r['cognition']['phase'] for r in rows)
    print('phases:',dict(ph))
    print('failures:',sum(1 for r in rows if r['cognition']['failure_detected']))
    print('corrections:',sum(1 for r in rows if r['cognition']['correction']))
    print('with action:',sum(1 for r in rows if r['action']))
    stats['supervised']=sum(1 for r in rows if r['supervise'])
    stats['failures']=sum(1 for r in rows if r['cognition']['failure_detected'])
    stats['corrections']=sum(1 for r in rows if r['cognition']['correction'])
    json.dump(dict(stats), open(os.path.join(ROOT,'reports','dataset_stats.json'),'w'), indent=2)

if __name__=='__main__': main()
