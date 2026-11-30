"""Route 3 (PLAN.md W1/W3): texture + watershed features at 14 px/mm (soil-sand-prep output) -> sieve truth of the
SandSnap sands, GroupKFold by site (set1 folder: by sample) vs constant; applied to the test-photo windows at 14 px/mm.
Gate 3: test windows' features vs the SandSnap range (|z| > 3 counts as out of range).

python -P src/ss_texture.py   (reads cache/kaggle_prep/*.csv; seconds)
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE  # noqa: E402

IN = os.path.join(CACHE, 'kaggle_prep'); LAB = ['d10', 'd16', 'd25', 'd50', 'd65', 'd75', 'd84', 'd90']
ZP = norm.ppf([.10, .16, .25, .50, .65, .75, .84, .90])

if __name__ == '__main__':
    F = pd.read_csv(f'{IN}/feats.csv', encoding='utf-8'); F = F[F.R == 14.0]
    tex = [c for c in F.columns if c[:1] in 'ep' and c[1:].isdigit()] + ['centroid', 'grad'] + [c for c in F.columns if c.startswith('ls')]
    ws = [c for c in F.columns if c.startswith('ws_')]
    ss = pd.read_csv(f'{IN}/meta_ss.csv', encoding='utf-8').merge(F, on='key')
    fit_ = np.array([np.polyfit(ZP, np.log(r), 1) for r in ss[LAB].values.astype(float)])
    ss['mu'], ss['sig'] = fit_[:, 1], fit_[:, 0]
    ss['F0p63'] = 100 * norm.cdf((np.log(0.63) - ss.mu) / ss.sig); ss['F0p2'] = 100 * norm.cdf((np.log(0.2) - ss.mu) / ss.sig)
    ss['grp'] = np.where(ss.site.str.startswith('tiles_'), 's' + ss['sample'].astype(str), ss.site)
    ss = ss.dropna(subset=ws)
    te = pd.read_csv(f'{IN}/meta_comp.csv', encoding='utf-8').merge(F, on=['key', 'R'] if 'R' in F else 'key')
    te = te[te.split == 'test'].dropna(subset=ws)
    print(f'SandSnap @14: {len(ss)} tiles, {ss["sample"].nunique()} samples, {ss.grp.nunique()} groups | test windows {len(te)}, samples {te["sample"].nunique()}')
    sand = te.groupby('sample')['ws_lb_0.63'].median(); sand = sand[sand.index.str.contains('Airbus|Kleinkummer')].index
    # gate 3: out-of-range share per test sand
    mu_, sd_ = ss[tex + ws].mean(), ss[tex + ws].std()
    z = ((te.groupby('sample')[tex + ws].median() - mu_) / sd_).loc[sand]
    print('gate 3: features with |z|>3 per sand:', (z.abs() > 3).sum(1).to_dict(), '| worst:', z.abs().max().sort_values().tail(4).round(1).to_dict())
    models = {'ridge_tex': (tex, lambda: make_pipeline(StandardScaler(), Ridge(10.0))),
              'ridge_tex+ws': (tex + ws, lambda: make_pipeline(StandardScaler(), Ridge(10.0))),
              'hgb_tex+ws': (tex + ws, lambda: HistGradientBoostingRegressor(loss='absolute_error', max_iter=300, learning_rate=0.05))}
    out = {}
    for tgt in ('mu', 'F0p63', 'F0p2'):
        y = ss[tgt].values; S0 = ss.groupby('sample')[tgt].first()
        print(f'{tgt}: constant MAE (per sample) {np.abs(S0 - S0.median()).mean():.3f}')
        for name, (cols, mk) in models.items():
            oof = np.zeros(len(y))
            for tr, va in GroupKFold(5).split(ss, y, ss.grp):
                oof[va] = mk().fit(ss[cols].values[tr], y[tr]).predict(ss[cols].values[va])
            Sp = pd.Series(oof, index=ss.index).groupby(ss['sample']).mean()
            m = mk().fit(ss[cols].values, y); pt = pd.Series(m.predict(te[cols].values), index=te.index).groupby(te['sample']).median()
            out[(tgt, name)] = pt.loc[sand]
            print(f'  {name:13s} CV MAE {np.abs(Sp - S0.loc[Sp.index]).mean():.3f}')
    R = pd.DataFrame(out); R.columns = [f'{a}|{b}' for a, b in R.columns]
    for c in [c for c in R.columns if c.startswith('mu|')]:
        R[c.replace('mu|', 'd50|')] = np.exp(R.pop(c))
    R.round(2).to_csv(os.path.join(CACHE, 'ss_texture_test.csv')); print(R.round(2).to_string())
