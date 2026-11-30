"""Audit of the Segment-Anything stone readings behind the non-sands' 20 / 63 mm values (11-28). Diagnostic only.
Question: is the area share of big stones (A20, A63) measured the same way on train and test photos (field of view,
share of stone area in masks cut by the frame), and how well does it track the sieve labels on the train gravels?
python -P research/scripts_2026-11-28/stone_audit.py -> cache/stone_audit.csv
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
from common import Y

M = pd.read_csv('cache/kaggle_sam/masks.csv'); P = pd.read_csv('cache/kaggle_sam/photos.csv').set_index('photo')
M = M.join(P[['R', 'H', 'W']], on='photo'); M['b'] = M['minor'] / M.R; M['bmaj'] = M['major'] / M.R; M['share'] = M.area / (M.H * M.W)
ok = (M.solidity >= 0.80) & (M.frac_cov <= 0.30) & (M.area <= 0.35 * M.H * M.W) & ~((M.border == 1) & (M.g_mean < 0.18)); M = M[ok]
rows = []
for s, ph in P.groupby('sample'):
    d = M[M.photo.isin(ph.index)]; r = dict(sample=s, split=ph.split.iloc[0], n_photos=len(ph), fov_mm2=float((ph.H * ph.W / ph.R ** 2).median()))
    for thr in (6.3, 20, 63):
        x = d[d.b >= thr]
        r[f'A{thr:g}'] = 100 * x.groupby('photo').share.sum().reindex(ph.index).fillna(0).mean()
        r[f'cut{thr:g}'] = (x.area * x.border).sum() / max(x.area.sum(), 1)      # share of that stone area in masks touching the frame
        r[f'n{thr:g}'] = len(x) / len(ph)
        xin = x[x.border == 0]                                                   # Miles-Lantuejoul: only whole stones, weighted by the chance of being whole
        w = (xin.W * xin.H) / ((xin.W - (xin.x1 - xin.x0)).clip(lower=1) * (xin.H - (xin.y1 - xin.y0)).clip(lower=1))
        r[f'ML{thr:g}'] = 100 * (xin.share * w).groupby(xin.photo).sum().reindex(ph.index).fillna(0).mean()
    r['A20_sd_photos'] = 100 * d[d.b >= 20].groupby('photo').share.sum().reindex(ph.index).fillna(0).std()
    r['max_minor_mm'] = d.b.max(); rows.append(r)
T = pd.DataFrame(rows).set_index('sample'); T.to_csv('cache/stone_audit.csv')
pd.set_option('display.width', 250)
g = [s for s in Y.index if Y.at[s, '2'] < 80 and s in T.index]
A = T.loc[g].join((100 - Y.loc[g, ['6.3', '20', '63']]).rename(columns=lambda c: 'true>' + c)).sort_values('true>20')
cols = ['n_photos', 'fov_mm2', 'A20', 'ML20', 'cut20', 'true>20', 'A63', 'ML63', 'cut63', 'true>63', 'A20_sd_photos']
print('train gravels (true % < 2 mm under 80):'); print(A[cols].round(1).to_string())
ns = ['HPC_Audorfring', 'HPC_Muenster_BS6_9_0-10m', 'HPC_Testfeld Lidl WHV']
print('test non-sands:'); print(T.loc[ns, [c for c in cols if not c.startswith('true')]].round(1).to_string())


def loo(x, y):
    p = np.zeros(len(y))
    for i in range(len(y)):
        k = np.arange(len(y)) != i; a, b = np.polyfit(x[k], y[k], 1); p[i] = a * x[i] + b
    return p


for thr, c in ((20, '20'), (63, '63'), (6.3, '6.3')):
    y = A['true>' + c].values
    for nm in (f'A{thr:g}', f'ML{thr:g}'):
        x = A[nm].values; k = np.polyfit(x, y, 1); p = loo(x, y)
        print(f'{nm:>6} -> true>{c}: line {k[0]:.2f}x + {k[1]:.1f}, r {np.corrcoef(x, y)[0, 1]:.2f}, LOO MAE {np.abs(p - y).mean():.1f} (mean-only {np.abs(y - y.mean()).mean():.1f}); '
              + ', '.join(f"{s[4:12]} {100 - (k[0] * T.at[s, nm] + k[1]):.0f}" for s in ns) + ' = % finer on test')
print('median field of view mm2: train %.0f, test %.0f; median share of >=20 mm stone area cut by the frame: train %.2f, test %.2f'
      % (T[T.split == 'train'].fov_mm2.median(), T[T.split == 'test'].fov_mm2.median(), A.cut20.median(), T.loc[ns, 'cut20'].median()))
