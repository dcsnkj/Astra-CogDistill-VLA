#!/usr/bin/env python3
"""Aggregate evaluation JSONs into the final comparison table.

Also recomputes the Astra teacher's per-category success rate from the official
table so the teacher column is never a guess.
"""
from __future__ import annotations
import glob, json, os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = os.path.join(ROOT, '..', 'agent_fastwam_recovery_6h', 'splits')


def teacher_table():
    sp = pd.read_parquet(os.path.join(SPLITS, 'robodojo_split.parquet'))
    hold = sp[sp.split == 'B']
    out = {
        'n': int(len(hold)),
        'success_rate': float((hold.outcome == 'success').mean()),
        'mean_score': float(hold.score.mean()),
        'per_category': {},
    }
    for c, g in hold.groupby('category'):
        out['per_category'][c] = {
            'n': int(len(g)),
            'success_rate': float((g.outcome == 'success').mean()),
            'mean_score': float(g.score.mean()),
        }
    return out


def load(path):
    if not os.path.exists(path):
        return None
    return json.load(open(path))


def main():
    t = teacher_table()
    zs = load(os.path.join(ROOT, 'reports', 'eval_zeroshot.json'))
    a = load(os.path.join(ROOT, 'reports', 'eval_action_sft.json'))
    b = load(os.path.join(ROOT, 'reports', 'eval_cogdistill.json'))

    def cell(d, key, default='Pending'):
        if not d:
            return default
        v = d
        for k in key.split('.'):
            if not isinstance(v, dict) or k not in v:
                return default
            v = v[k]
        return v

    rows = [
        ('Action JSON valid rate', cell(zs, 'json_valid_rate'), cell(a, 'json_valid_rate'), cell(b, 'json_valid_rate')),
        ('Action command accuracy', cell(zs, 'action_command_acc'), cell(a, 'action_command_acc'), cell(b, 'action_command_acc')),
        ('Phase accuracy', cell(zs, 'phase_acc'), cell(a, 'phase_acc'), cell(b, 'phase_acc')),
        ('Failure P', cell(zs, 'failure_detection.precision'), cell(a, 'failure_detection.precision'), cell(b, 'failure_detection.precision')),
        ('Failure R', cell(zs, 'failure_detection.recall'), cell(a, 'failure_detection.recall'), cell(b, 'failure_detection.recall')),
        ('Failure F1', cell(zs, 'failure_detection.f1'), cell(a, 'failure_detection.f1'), cell(b, 'failure_detection.f1')),
        ('N evaluated', cell(zs, 'n'), cell(a, 'n'), cell(b, 'n')),
    ]
    print(f"\n=== Teacher (Astra) on held-out Part B: n={t['n']} "
          f"SR={t['success_rate']:.4f} score={t['mean_score']:.4f} ===\n")
    print(f"{'metric':26s} {'zeroshot':>12s} {'action_SFT':>12s} {'cog_distill':>12s}")
    for name, z, aa, bb in rows:
        def f(x):
            return f"{x:.4f}" if isinstance(x, (int, float)) else str(x)
        print(f"{name:26s} {f(z):>12s} {f(aa):>12s} {f(bb):>12s}")

    print("\n=== per-category command accuracy ===")
    cats = sorted(t['per_category'])
    print(f"{'category':18s} {'A_cmd':>8s} {'B_cmd':>8s} {'A_json':>8s} {'B_json':>8s}")
    for c in cats:
        def g(d, k):
            pc = (d or {}).get('per_category', {}).get(c, {})
            return pc.get(k, 'Pending')
        print(f"{c:18s} {str(g(a,'cmd_acc')):>8s} {str(g(b,'cmd_acc')):>8s} "
              f"{str(g(a,'json_rate')):>8s} {str(g(b,'json_rate')):>8s}")

    out = {'teacher': t, 'zeroshot': zs, 'action_sft': a, 'cogdistill': b,
           'table': {n: {'zeroshot': z, 'action_sft': aa, 'cogdistill': bb}
                     for n, z, aa, bb in rows}}
    json.dump(out, open(os.path.join(ROOT, 'reports', 'metrics.json'), 'w'), indent=2)
    print('\n[ok] reports/metrics.json')


if __name__ == '__main__':
    main()
