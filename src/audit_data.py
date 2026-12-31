"""Full data audit over the real RoboDojo shards + traces + split manifests."""
import glob, gzip, json, os, sys, collections
import pandas as pd, numpy as np
sys.path.insert(0,'src')
from trace_parser import parse_trace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SP = os.path.join(ROOT, '..', 'agent_fastwam_recovery_6h', 'splits')
RAW = os.path.join(ROOT, 'data', 'raw')

def main():
    shards = sorted(glob.glob(os.path.join(ROOT,'..','agent_fastwam_recovery_6h',
                                           'data_probe','aap','shards','*.parquet')))
    cols = ['episode_id','task','base_task','category','variant','layout_id',
            'layout_role','outcome','score','official','timing','tools','traces',
            'agent_messages','instruction','videos']
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in shards], ignore_index=True)
    print(f'== episodes ==  {len(df)}')

    split = pd.read_parquet(os.path.join(SP,'robodojo_split.parquet'))
    m = dict(zip(split.episode_id, split.split))
    df['split'] = df.episode_id.map(m)
    print('assigned to A/B:', df.split.notna().sum(), ' unassigned(dropped):', df.split.isna().sum())

    print('\n-- per split --')
    for s in ('A','B'):
        g = df[df.split==s]
        print(f'  {s}: n={len(g)}  success={int((g.outcome=="success").sum())} '
              f'({(g.outcome=="success").mean():.4f})  mean_score={g.score.mean():.4f}')

    print('\n-- category x split --')
    print(pd.crosstab(df.category, df.split, margins=True).to_string())

    print('\n-- score distribution by split --')
    print(df.groupby('split').score.describe()[['mean','std','min','max']].to_string())

    # tool statistics
    print('\n-- tool call statistics (from tools struct) --')
    ts = collections.Counter()
    for d in df.tools:
        if isinstance(d, dict):
            for k,v in d.items(): ts[k]+=int(v)
    print(' ', dict(ts))

    # traces on disk
    have = set(os.path.basename(p).replace('.jsonl.gz','')
               for p in glob.glob(os.path.join(RAW,'traces','*.jsonl.gz')))
    print(f'\n-- traces on disk: {len(have)}/{len(df)}')

    # parse a sample for step-level stats
    ev = df[df.episode_id.isin(have)].copy()
    print(f'-- episodes with trace available: {len(ev)}')
    recs_all=[]; per_ep=[]
    toolc=collections.Counter(); okc=collections.Counter()
    nstate=0; ntot=0
    for _, r in ev.iterrows():
        p = os.path.join(RAW,'traces', r.episode_id+'.jsonl.gz')
        try:
            recs = parse_trace(p, r.episode_id)
        except Exception:
            continue
        per_ep.append(len(recs))
        for x in recs:
            ntot+=1
            toolc[x['tool']]+=1
            okc[str(x['result_ok'])]+=1
            if x.get('state_joints_left') and x.get('state_joints_right'):
                nstate+=1
            recs_all.append(x)
    print(f'  total step-level calls: {ntot}')
    print(f'  mean decisions/episode: {np.mean(per_ep):.2f}  median {np.median(per_ep):.0f}  max {max(per_ep)}')
    print(f'  tool distribution: {dict(toolc)}')
    print(f'  result_ok distribution: {dict(okc)}')
    print(f'  calls with BOTH-arm joint state recovered: {nstate} ({nstate/max(1,ntot)*100:.1f}%)')

    json.dump({
        'n_episodes': int(len(df)),
        'per_split': {s:{'n':int((df.split==s).sum()),
                         'success':int((df[df.split==s].outcome=='success').sum())} for s in ('A','B')},
        'tools': dict(ts), 'step_calls': ntot,
        'mean_decisions': float(np.mean(per_ep)) if per_ep else None,
        'tools_step': dict(toolc), 'result_ok': dict(okc),
        'calls_with_joints': nstate,
    }, open(os.path.join(ROOT,'reports','data_audit_raw.json'),'w'), indent=2)
    print('\n[ok] reports/data_audit_raw.json')

if __name__ == '__main__':
    main()
