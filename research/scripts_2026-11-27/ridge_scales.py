"""Texture ridge at 1.42 vs 4.5 px/mm vs both vs the average of the two predictions (11-27). CV on train only
(LOSO and site groups; all soils and the true gravels), plus what each gives for the three test non-sands at 2 mm.
python -P research/scripts_2026-11-27/ridge_scales.py -> cache/ridge_scales.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from baseline import design, fitpred, per_sample
from common import CACHE, SUB, emd, COLS, TRAIN_IDS, Y, site_groups, fix
F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl'))
NS = [s for s in SUB.sample_id if 'Airbus' not in s and 'Klein' not in s]; grav = Y.loc[TRAIN_IDS, '2'] < 80


def oof(scales, groups, alpha=30):
    X = design(F, scales, False); tr = X[X.split == 'train']; out = []
    for g in sorted(set(groups.values())):
        held = [s for s in TRAIN_IDS if groups[s] == g]
        a, b = tr[~tr['sample'].isin(held)], tr[tr['sample'].isin(held)]; out.append(per_sample(b, fitpred(a, b, alpha)))
    return pd.concat(out).loc[TRAIN_IDS]


def test(scales, alpha=30):
    X = design(F, scales, False); tr, te = X[X.split == 'train'], X[X.split == 'test']
    return per_sample(te, fitpred(tr, te, alpha)).loc[SUB.sample_id]


rows = []; G = {'loso': {s: s for s in TRAIN_IDS}, 'site': site_groups()}
O = {(n, k): oof(sc, g) for n, g in G.items() for k, sc in (('1.42', [1.42]), ('4.5', [4.5]), ('both', [1.42, 4.5]))}
T = {k: test(sc) for k, sc in (('1.42', [1.42]), ('4.5', [4.5]), ('both', [1.42, 4.5]))}
for n in G:
    O[(n, 'avg')] = pd.DataFrame(fix((O[(n, '1.42')].values + O[(n, '4.5')].values) / 2), index=TRAIN_IDS, columns=COLS)
T['avg'] = pd.DataFrame(fix((T['1.42'].values + T['4.5'].values) / 2), index=T['1.42'].index, columns=COLS)
for k in ('1.42', '4.5', 'both', 'avg'):
    r = dict(model=k)
    for n in G:
        e = pd.Series(emd(Y.loc[TRAIN_IDS].values, O[(n, k)].values), index=TRAIN_IDS); r[n] = e.mean(); r[n + '_grav'] = e[grav].mean(); r[n + '_mae2_grav'] = (O[(n, k)].loc[grav[grav].index, '2'] - Y.loc[grav[grav].index, '2']).abs().mean()
    for s in NS:
        r[s[4:9] + '_2'] = T[k].at[s, '2']; r[s[4:9] + '_20'] = T[k].at[s, '20']
    rows.append(r)
D = pd.DataFrame(rows).set_index('model'); D.to_csv(os.path.join(CACHE, 'ridge_scales.csv')); pd.set_option('display.width', 250); print(D.round(1).to_string())
