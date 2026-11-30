"""Search-rotation item (diagnostic, read-only on cache/): per-column out-of-fold error of the finals' exact non-sand route
on the train soils the router sends down that route. Asked for by the Opus seat of debate 2.
Route as in the finals: router = 1.42 px/mm ridge (% < 2 mm < 80 -> non-sand); values = 4.5 px/mm ridge; the pipeline's
gravel rule with its biases refitted without the held-out soil; no cover line at 2 mm; 20 mm from the stone line fitted
on the other non-sand train soils; 63 mm capped by the cobble share; isotonic repair.
python -P research/scripts_2026-11-28/gravel_oof_cols.py   -> cache/gravel_oof_cols.csv
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
import numpy as np, pandas as pd
import final as Fm
from final import CACHE, COLS, TRAIN_IDS, Y, SANDY, CFG, design, oof_one, stereo_table, gravel_tail, gravel_biases, fix, emd
from stones import stone_table

F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl')); G = {s: s for s in TRAIN_IDS}
P14 = oof_one(design(F, [1.42], False), G); P45 = oof_one(design(F, [4.5], False), G)
St = stereo_table(os.path.join(CACHE, 'stereo_4.5_all_8-2.5.pkl')); S = 100 * stone_table()[0]
gr = [s for s in TRAIN_IDS if P14.at[s, '2'] < SANDY]
out = {}
for name, P in (('fine', P45), ('coarse', P14)):
    Q = {}
    for s in gr:
        rest = [t for t in TRAIN_IDS if t != s]; gv = [t for t in rest if P14.at[t, '2'] < SANDY]
        cb, b20 = gravel_biases(P, St, rest)
        q = gravel_tail(P.loc[[s]].copy(), [s], St, CFG['gw'], CFG['gmode'], cb, b20).loc[s].astype(float)
        q['20'] = float(np.clip(100 - np.polyval(np.polyfit(S.loc[gv, 'A20'], 100 - Y.loc[gv, '20'], 1), S.at[s, 'A20']), 0, 100))
        q['63'] = min(q['63'], 100 - S.at[s, 'A63'])
        Q[s] = q
    Q = pd.DataFrame(Q).T[COLS].astype(float); Q[COLS] = fix(Q[COLS].values); out[name] = Q
T = Y.loc[gr, COLS]; w = np.diff(np.log10([float(c) for c in COLS]))
pd.set_option('display.width', 220)
for name, Q in out.items():
    d = Q - T; e = pd.Series(emd(T.values, Q.values), index=gr)
    tab = pd.DataFrame({'mean signed': d.mean(), 'median signed': d.median(), 'mean abs': d.abs().mean(), 'EMD share': (d.abs().mean() * np.append(w, 0))}).T
    print(f'--- {name} ridge values, {len(gr)} non-sand-routed train soils: mean EMD {e.mean():.2f}, median {e.median():.2f}')
    print(tab.round(1).to_string())
    if name == 'fine':
        pd.concat([Q.add_prefix('p_'), T.add_prefix('t_'), e.rename('emd')], axis=1).round(2).to_csv(os.path.join(CACHE, 'gravel_oof_cols.csv'))
        clean = [s for s in gr if Y.at[s, '0.063'] < 10]
        print('soils with under 10 % fines:', len(clean), '| their mean signed error per column:'); print(d.loc[clean].mean().round(1).to_frame().T.to_string(index=False))
        print('per soil (pred - truth) at 0.063 / 0.2 / 0.63 / 2 / 6.3 / 20 and EMD:')
        print(pd.concat([d[['0.063', '0.2', '0.63', '2', '6.3', '20']], T['0.063'].rename('t063'), e.rename('emd')], axis=1).round(1).sort_values('t063').to_string())
