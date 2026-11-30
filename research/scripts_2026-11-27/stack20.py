"""20 mm of the non-sands: stack of the pipeline value and the Segment-Anything stone share (11-27).
Train check, leave-one-out on the gravel-routed soils: 100 - true20 ~ c0 + c1 * (100 - rule20) + c2 * A20,
compared with the rule, the stone line alone and their mean; all with the finer columns scaled by new20 / old20.
python -P research/scripts_2026-11-27/stack20.py -> cache/stack20.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
import final as F
from stones import stone_table
from common import CACHE, COLS, emd, fix, TRAIN_IDS, Y
X = F.design(pd.read_pickle(os.path.join(CACHE, 'feats.pkl')), [1.42], False)
St = F.stereo_table(os.path.join(CACHE, 'stereo_4.5_all_8-2.5.pkl')); S = 100 * stone_table()[0]
Po = F.oof(X, {s: s for s in TRAIN_IDS}); gr = [s for s in TRAIN_IDS if Po.at[s, '2'] < F.SANDY]; i20 = COLS.index('20')
Q = {}
for s in gr:
    rest = [r for r in gr if r != s]; ref = Y.loc[[r for r in TRAIN_IDS if r != s]]; ref = ref[ref['2'] >= F.SANDY]
    cb = float((F.cover63(Po, rest, St) - Y.loc[rest, '6.3']).mean()); b20 = F.gravel_biases(Po, St, [r for r in TRAIN_IDS if r != s])[1]
    Q[s] = F.pipeline(Po.loc[[s]], St, ref, dict(rule='pred', tail='cover2', fines=False, gw=0.5, gmode='cover', cb=cb, b20=b20))[0].loc[s, COLS].values.astype(float)
old = pd.Series({s: Q[s][i20] for s in gr}); rows = []


def put(q, n20, scale=True):
    b = q.copy()
    if scale:
        b[:i20] *= n20 / max(q[i20], 1e-6)
    b[i20] = n20; return fix(b[None])[0]


for s in gr:
    rest = [r for r in gr if r != s]; y = Y.loc[s].values; q = Q[s]
    k = np.polyfit(S.loc[rest, 'A20'], 100 - Y.loc[rest, '20'], 1); line = float(np.clip(100 - (k[0] * S.at[s, 'A20'] + k[1]), 0, 100))
    M = np.column_stack([np.ones(len(rest)), 100 - old[rest].values, S.loc[rest, 'A20'].values]); c = np.linalg.lstsq(M, 100 - Y.loc[rest, '20'].values, rcond=None)[0]
    stk = float(np.clip(100 - (c[0] + c[1] * (100 - q[i20]) + c[2] * S.at[s, 'A20']), 0, 100))
    e = lambda v: emd(y[None], v[None])[0]
    rows.append(dict(soil=s, rule=e(q), line_sc=e(put(q, line)), mean_sc=e(put(q, (q[i20] + line) / 2)), stack_sc=e(put(q, stk)), stack=e(put(q, stk, False)), old20=q[i20], line20=line, stack20=stk, true20=y[i20]))
D = pd.DataFrame(rows).set_index('soil'); D.loc['MEAN'] = D.mean(); D.loc['MAE20'] = [np.nan] * 5 + [(D.old20[:-1] - D.true20[:-1]).abs().mean(), (D.line20[:-1] - D.true20[:-1]).abs().mean(), (D.stack20[:-1] - D.true20[:-1]).abs().mean(), np.nan]
D.to_csv(os.path.join(CACHE, 'stack20.csv')); pd.set_option('display.width', 200); print(D.round(1).to_string())
