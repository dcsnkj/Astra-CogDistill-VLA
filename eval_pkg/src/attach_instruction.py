"""Attach the episode instruction to every step sample (from the official table)."""
import glob,json,os
import pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
shards=sorted(glob.glob(os.path.join(ROOT,'..','agent_fastwam_recovery_6h',
                                     'data_probe','aap','shards','*.parquet')))
df=pd.concat([pd.read_parquet(f,columns=['episode_id','instruction','task','category','outcome','score'])
              for f in shards],ignore_index=True)
m={r.episode_id:{'instruction':r.instruction,'task':r.task,'category':r.category,
                 'outcome':r.outcome,'score':float(r.score or 0)} for r in df.itertuples()}
p=os.path.join(ROOT,'data','manifests','steps_all.jsonl')
out=os.path.join(ROOT,'data','manifests','steps_enriched.jsonl')
n=0
with open(p) as fi, open(out,'w') as fo:
    for line in fi:
        r=json.loads(line)
        info=m.get(r['episode_id'])
        if info:
            r['instruction']=info['instruction']; r['task']=info['task']
            r['category']=info['category']; r['outcome']=info['outcome']; r['score']=info['score']
        fo.write(json.dumps(r,ensure_ascii=False)+'\n'); n+=1
print('wrote',n,out,os.path.getsize(out))
