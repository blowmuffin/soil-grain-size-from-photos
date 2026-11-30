"""Follow-up of gravel_oof_cols.py (diagnostic, read-only): would a constant per-column correction of the non-sand route,
fitted on the non-sand-routed train soils, help? (a) nested leave-one-out on train; (b) what the public re-fit truths say
about the two public non-sands (grade R, never a number in a file); (c) how far the private non-sand row would move.
python -P research/scripts_2026-11-28/gravel_bias_check.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
import numpy as np, pandas as pd
from common import CACHE, SUBS, COLS, emd, fix

D = pd.read_csv(os.path.join(CACHE, 'gravel_oof_cols.csv'), index_col=0)
Q = D[[c for c in D.columns if c.startswith('p_')]].rename(columns=lambda c: c[2:]); T = D[[c for c in D.columns if c.startswith('t_')]].rename(columns=lambda c: c[2:])
gr = list(Q.index); e0 = pd.Series(emd(T.values, Q.values), gr)
SETS = {'0.63,2': ['0.63', '2'], '0.2,0.63,2': ['0.2', '0.63', '2'], '0.063..2': ['0.063', '0.2', '0.63', '2'], 'all<=20': COLS[:9]}
print(f'train, {len(gr)} non-sand-routed soils, uncorrected mean EMD {e0.mean():.2f}')
for name, cs in SETS.items():
    for stat in ('mean', 'median'):
        e1 = {}
        for s in gr:
            o = [t for t in gr if t != s]; b = getattr((Q.loc[o, cs] - T.loc[o, cs]), stat)()
            q = Q.loc[[s]].copy(); q[cs] = q[cs] - b.values; q[COLS] = fix(q[COLS].values); e1[s] = emd(T.loc[[s]].values, q.values)[0]
        e1 = pd.Series(e1)
        print(f'  columns {name:11s} {stat:6s}: leave-one-out mean EMD {e1.mean():.2f} ({e1.mean() - e0.mean():+.2f}), wins {(e1 < e0 - 1e-9).sum()} losses {(e1 > e0 + 1e-9).sum()}, worst change {(e1 - e0).max():+.1f}')
# public re-fit truths (8 solutions x 3 public soils), diagnostic
rt = pd.read_csv(os.path.join(CACHE, 'route_test.csv')); pub = rt['sample'].tolist()[:3]; non = rt.loc[rt.sand == 0, 'sample'].tolist()
F = pd.read_csv(os.path.join(SUBS, 'final_w4_s0.56_ens_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine.csv')).set_index('sample_id')[COLS]
tr = np.load(os.path.join(CACHE, 'public_refit2_truths.npy'))
for name, cs in SETS.items():
    b = (Q[cs] - T[cs]).mean(); C = F.copy(); C.loc[non, cs] = C.loc[non, cs] - b.values; C[COLS] = fix(C[COLS].values)
    dif = []
    for k in range(tr.shape[0]):
        cur = sum(emd(tr[k, i][None, :], F.loc[[s]].values)[0] for i, s in enumerate(pub) if s in non)
        new = sum(emd(tr[k, i][None, :], C.loc[[s]].values)[0] for i, s in enumerate(pub) if s in non)
        dif.append(new - cur)
    priv = [s for s in non if s not in pub]
    mv = emd(F.loc[priv].values, C.loc[priv].values)
    print(f'  columns {name:11s}: public non-sands, summed EMD change over the 8 re-fit solutions: median {np.median(dif):+.1f} (min {min(dif):+.1f}, max {max(dif):+.1f}) = {np.median(dif) / 3:+.2f} public | private non-sand row moves {mv.sum():.1f} EMD = {mv.sum() / 7:.2f} points')
