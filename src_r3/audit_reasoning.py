"""Audit how much teacher reasoning text is recoverable for D3/D4 distillation."""
import json, gzip, glob, os, sys, re, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_parser import parse_trace

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
files = sorted(glob.glob(f'{R}/data/raw/traces/*.jsonl.gz'))

PAT = re.compile(
    r'\b(?:because|since|so|therefore|thus|'
    r'(?:the|its|their)\s+\w+\s+(?:shifted|slipped|fell|dropped|missed|'
    r'was blocked|did not|didn\'t|failed)|'
    r'I(?:' "'" r'll| will| am|' "'" r'm)\s+\w+)', re.I)

n_ep = 0
n_msg = 0
n_after_fail = 0
with_causal = 0
phrases = collections.Counter()
samples = []

for f in files:
    eid = os.path.basename(f).replace('.jsonl.gz', '')
    try:
        recs = parse_trace(f, eid)
    except Exception:
        continue
    n_ep += 1
    prev_failed = False
    for r in recs:
        m = r.get('teacher_message')
        if m:
            n_msg += 1
            low = m.lower()
            has_causal = bool(re.search(r'\bbecause\b|\bso\b|\bsince\b|\bso that\b', low))
            if has_causal:
                with_causal += 1
            if prev_failed:
                n_after_fail += 1
                if len(samples) < 8:
                    samples.append(m.strip()[:220])
            for kw in ('slipped','shifted','dropped','fell','missed','blocked',
                       'not aligned','recovered','retry','correcting','adjust'):
                if kw in low:
                    phrases[kw] += 1
        prev_failed = (r.get('result_ok') is False)

print(f'episodes                : {n_ep}')
print(f'teacher messages        : {n_msg}')
print(f'  with causal connector : {with_causal}  ({with_causal/max(1,n_msg)*100:.1f}%)')
print(f'  right after a failure : {n_after_fail}')
print()
print('keyword hits:', dict(phrases.most_common(10)))
print()
print('--- failure-adjacent samples ---')
for s in samples:
    print('  •', s.replace('\n',' '))
