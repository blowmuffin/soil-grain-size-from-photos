"""Nested leave-one-out of the whole gravel row on the gravel-routed TRAIN soils, for every combination of
  g2w  : weight of the stone-cover line at 2 mm (0, 0.5, 1)          [final.py]
  s63  : 6.3 mm from the pipeline rule / mean with the SAM stone line / SAM line
  s20  : 20 mm  from the pipeline rule / mean with the SAM stone line / SAM line
All lines and biases are refitted without the held-out soil. Reports mean EMD on the 11 routed gravels and on the
stone-dominated ones (cover > 0.2, the soils that look like Lidl). Decides Lidl's row; nothing is fitted on test."""
import os, sys, itertools
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import final as Fm
from final import *
from baseline import design
from stones import stone_table
F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl')); X = design(F, [1.42], False)
St = stereo_table(os.path.join(CACHE, 'stereo_4.5_all_8-2.5.pkl')); S = 100 * stone_table()[0]
Pl = oof(X, {s: s for s in TRAIN_IDS}); gr = [s for s in TRAIN_IDS if Pl.at[s, '2'] < SANDY]; big = [s for s in gr if St.at[s, 'cov_gt2'] > 0.2]
rows = []
for g2w in (0.0, 0.5, 1.0):
    Q, SL = {}, {}
    for s in gr:
        rest = [t for t in TRAIN_IDS if t != s]; gv = [t for t in rest if Pl.at[t, '2'] < SANDY]; c = dict(Fm.CFG, fines=False, g2w=g2w)
        Pb = Pl
        if g2w:
            c['g2fit'] = g2_fit(Pl, St, rest); Pb = gravel_p2(Pl, gv, St, c['g2fit'], g2w)
        c['cb'] = float((cover63(Pb, gv, St) - Y.loc[gv, '6.3']).mean()); c['b20'] = gravel_biases(Pl, St, rest)[1]
        Q[s] = pipeline(Pl.loc[[s]], St, Y.loc[rest][Y.loc[rest, '2'] >= SANDY], c)[0].loc[s]
        SL[s] = {col: 100 - np.polyval(np.polyfit(S.loc[gv, a], 100 - Y.loc[gv, col], 1), S.at[s, a]) for col, a in (('6.3', 'A6.3'), ('20', 'A20'))}
    Q = pd.DataFrame(Q).T.astype(float); SL = pd.DataFrame(SL).T.clip(0, 100)
    for s63, s20 in itertools.product(('rule', 'mean', 'sam'), repeat=2):
        P = Q.copy()
        for col, o in (('6.3', s63), ('20', s20)):
            if o != 'rule':
                P[col] = SL[col] if o == 'sam' else (P[col] + SL[col]) / 2
        P[COLS] = fix(P[COLS].values); e = pd.Series(emd(Y.loc[gr].values, P.loc[gr].values), index=gr)
        rows.append(dict(g2w=g2w, s63=s63, s20=s20, all11=e.mean(), stone9=e[big].mean(), H374=e['H374'], worst=e.max()))
R = pd.DataFrame(rows).sort_values('all11'); R.to_csv('cache/gravel_variants.csv', index=False)
pd.set_option('display.width', 200); print(f'{len(gr)} routed gravels, {len(big)} stone-dominated'); print(R.round(2).to_string(index=False))
