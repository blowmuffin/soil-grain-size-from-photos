"""When the CNN family and the DINO ridge disagree on a sand's d50, where does the sieve truth lie? (11-27)
SandSnap out-of-fold predictions, per sample. u = (truth - dino) / (cnn - dino): 0 = DINO right, 1 = CNN right,
0.5 = the mean right, outside [0, 1] = both on the same side. Used to place the two finals; nothing from test.
python -P research/scripts_2026-11-27/family_disagree.py -> cache/family_disagree.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from common import CACHE
o = lambda v: pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv')).groupby('sample').agg(p=('mu_p', 'median'), mu=('mu', 'first'))
C = pd.concat([o(v).p for v in ('cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7')], axis=1).mean(axis=1); Dn = o('dino')
D = pd.DataFrame({'cnn': C, 'dino': Dn.p, 'mu': Dn.mu}).dropna(); D['diff'] = D.cnn - D.dino; D['u'] = (D.mu - D.dino) / D['diff']
D.to_csv(os.path.join(CACHE, 'family_disagree.csv'))
print(f'n = {len(D)}; sd of (cnn - dino) = {D["diff"].std():.3f} ln; test sands: KK 2-2 +0.31, KK 2-3 +0.20, KK 18-3 -0.11')
for lo in (0.08, 0.12, 0.16, 0.20):
    for name, s in (('cnn > dino', D[D['diff'] > lo]), ('|diff|', D[D['diff'].abs() > lo])):
        if len(s) < 4:
            continue
        e = lambda w: np.abs(s.mu - (w * s.cnn + (1 - w) * s.dino)).mean()
        pair = lambda a, b: np.minimum(np.abs(s.mu - (a * s.cnn + (1 - a) * s.dino)), np.abs(s.mu - (b * s.cnn + (1 - b) * s.dino))).mean()
        print(f'{name} by > {lo:.2f}: n={len(s):3d}  median u {s.u.median():+.2f}  share u<0 {np.mean(s.u < 0):.2f} in[0,1] {np.mean((s.u >= 0) & (s.u <= 1)):.2f} u>1 {np.mean(s.u > 1):.2f}'
              f' | MAE dino {e(0):.3f} mean {e(.5):.3f} cnn {e(1):.3f} | best-of-two per sample: dino+cnn {pair(0, 1):.3f} dino+mean {pair(0, .5):.3f} mean+cnn {pair(.5, 1):.3f}')
