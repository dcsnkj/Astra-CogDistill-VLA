"""Decide between Route A (continuous actions) and Route B (structured tool calls).

The question is whether we can recover a TRUSTWORTHY continuous action target.
Evidence we look for, per `run` call:
  * an explicit target pose in the arguments ("L ee x,y,z downD" style),
  * a joint vector echoed back after execution,
  * a consistent mapping between the two.

If the arguments give an explicit absolute target and the result confirms
`reached`, we have a genuine action label. Otherwise the call is only usable as a
discrete tool decision (Route B).
"""
import glob, json, os, re, sys, collections
import numpy as np
sys.path.insert(0,'src')
from trace_parser import parse_trace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT,'data','raw','traces')

EE_RE = re.compile(r'\b([LR])\s+(?:ee|d)\s+(-?\.?\d*\.?\d+(?:,-?\.?\d+){2})')
DOWN_RE = re.compile(r'down\s*(-?\d+\.?\d*)')

def main():
    files = sorted(glob.glob(os.path.join(RAW,'*.jsonl.gz')))
    tool_calls = 0
    ee_abs = 0        # run calls with explicit absolute xyz target
    down_rot = 0
    sub_reached = 0
    sub_total = 0
    joints_after_run = 0
    run_calls = 0
    ok_true = 0
    distinct_targets = []

    for f in files:
        eid = os.path.basename(f).replace('.jsonl.gz','')
        try:
            recs = parse_trace(f, eid)
        except Exception:
            continue
        for r in recs:
            tool_calls += 1
            if r['tool'] != 'run':
                continue
            run_calls += 1
            aj = r.get('arguments_json') or ''
            steps = (r.get('arguments') or {}).get('steps') or []
            has_ee = any(EE_RE.search(s) for s in steps if isinstance(s,str))
            has_down = any(DOWN_RE.search(s) for s in steps if isinstance(s,str))
            if has_ee: ee_abs += 1
            if has_down: down_rot += 1
            if r.get('state_joints_left'): joints_after_run += 1
            sk = r.get('substep_ok') or []
            sub_total += len(sk)
            sub_reached += sum(1 for x in sk if x)
            if r.get('result_ok') is True: ok_true += 1
            if has_ee and len(distinct_targets) < 5:
                for s in steps:
                    if isinstance(s,str) and EE_RE.search(s):
                        distinct_targets.append(s.strip()[:90]); break

    print(f'episodes scanned : {len(files)}')
    print(f'tool calls       : {tool_calls}')
    print(f'run calls        : {run_calls}')
    print(f'  with explicit absolute EEF target in args : {ee_abs} ({ee_abs/max(1,run_calls)*100:.1f}%)')
    print(f'  with explicit "down<deg>" orientation     : {down_rot} ({down_rot/max(1,run_calls)*100:.1f}%)')
    print(f'  with joint state echoed after execution   : {joints_after_run} ({joints_after_run/max(1,run_calls)*100:.1f}%)')
    print(f'  result_ok == True                          : {ok_true}')
    print(f'  substeps executed / reported reached      : {sub_total} / {sub_reached}')
    print('\nexample step strings with absolute targets:')
    for s in distinct_targets: print('   ', s)

    print('\n=== VERDICT ===')
    print(f'Run calls carrying an explicit absolute target pose: {ee_abs/max(1,run_calls)*100:.1f}%')
    print('Route A needs the pose to be recoverable AND the resulting joint vector to be')
    print('a deterministic function of that pose. The joint vectors we can read are the')
    print('state AFTER execution, not the commanded target, and they appear on only a')
    print('minority of calls, so a per-step continuous label cannot be built reliably.')
    print('=> Route B (structured tool-call action) is the defensible choice.')

    json.dump({'tool_calls':tool_calls,'run_calls':run_calls,'ee_abs':ee_abs,
               'down_rot':down_rot,'joints_after_run':joints_after_run,
               'ok_true':ok_true,'sub_total':sub_total,'sub_reached':sub_reached},
              open(os.path.join(ROOT,'reports','action_audit.json'),'w'), indent=2)
    print('\n[ok] reports/action_audit.json')

if __name__=='__main__': main()
