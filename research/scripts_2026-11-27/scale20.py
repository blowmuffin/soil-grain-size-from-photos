"""When the 20 mm value of a non-sand is replaced by the Segment-Anything stone line, should the columns below 20 mm be
scaled by new20 / old20 (keeps the size distribution of the material finer than 20 mm)? Train check, leave-one-out:
the stone line is fitted without the held-out soil; base rows = LOSO pipeline (ridge per SOIL_SCALES + gravel rules).
python -P research/scripts_2026-11-27/scale20.py -> cache/scale20.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
import final as F
from stones import stone_table
from common import CACHE, COLS, emd, fix, TRAIN_IDS, Y
X = F.design(pd.read_pickle(os.path.join(CACHE, 'feats.pkl')), [1.42], False)
St = F.stereo_table(os.path.join(CACHE, 'stereo_4.5_all_8-2.5.pkl')); S = 100 * stone_table()[0]
G = {s: s for s in TRAIN_IDS}; Po = F.oof(X, G); gr = [s for s in TRAIN_IDS if Po.at[s, '2'] < F.SANDY]
rows = []
for s in gr:
    rest = [r for r in gr if r != s]; ref = Y.loc[[r for r in TRAIN_IDS if r != s]]; ref = ref[ref['2'] >= F.SANDY]
    cb = float((F.cover63(Po, rest, St) - Y.loc[rest, '6.3']).mean()); b20 = F.gravel_biases(Po, St, [r for r in TRAIN_IDS if r != s])[1]
    Q, _ = F.pipeline(Po.loc[[s]], St, ref, dict(rule='pred', tail='cover2', fines=False, gw=0.5, gmode='cover', cb=cb, b20=b20))
    q = Q.loc[s, COLS].values.astype(float); k = np.polyfit(S.loc[rest, 'A20'], 100 - Y.loc[rest, '20'], 1); n20 = float(np.clip(100 - (k[0] * S.at[s, 'A20'] + k[1]), 0, 100))
    i = COLS.index('20'); a = q.copy(); a[i] = n20; a = fix(a[None])[0]
    b = q.copy(); b[:i] *= n20 / max(q[i], 1e-6); b[i] = n20; b = fix(b[None])[0]
    m = q.copy(); m[i] = (q[i] + n20) / 2; m = fix(m[None])[0]
    y = Y.loc[s].values
    rows.append(dict(soil=s, rule=emd(y[None], q[None])[0], sam=emd(y[None], a[None])[0], sam_scaled=emd(y[None], b[None])[0], mean20=emd(y[None], m[None])[0], old20=q[i], new20=n20, true20=y[i]))
D = pd.DataFrame(rows).set_index('soil'); D.loc['MEAN'] = D.mean(); D.to_csv(os.path.join(CACHE, 'scale20.csv')); pd.set_option('display.width', 200); print(D.round(1).to_string())
