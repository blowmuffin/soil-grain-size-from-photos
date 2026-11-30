"""Ledger row 20: does a sorting that follows the median size beat a constant on SandSnap?
Per sample: true sorting = the label (slope of ln-percentiles on probit z); the predictor uses the READER's out-of-fold
ln size (mean of the CNN and DINO families), because a rule in a file can only use the reading.
Outer folds: GroupKFold(5) by site group (as the kernels); inside each fold a and b of  sorting = a + b * ln(size)
are fitted on the other groups; the constant is their mean.  One SandSnap curve with reversed percentiles is left out.
Read-only.   python -P research/scripts_2026-11-29/sorting_trend_ss.py
"""
import os
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); CACHE = os.path.join(ROOT, 'cache')
CNN = ['cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7']; DIN = ['dino', 'dino2']
oof = lambda v: pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv'))
med = pd.DataFrame({v: oof(v).groupby('sample').mu_p.median() for v in CNN + DIN}); o = oof('cnn3')
o['grp'] = np.where(o.site.str.startswith('tiles_'), 's' + o['sample'].astype(str), o.site)
g0 = o.groupby('sample').agg(mu=('mu', 'first'), sig=('sig', 'first'), site=('site', 'first'), grp=('grp', 'first'))
D = med.join(g0).dropna(); D = D[D.sig > 0.05]; x = ((D[CNN].mean(axis=1) + D[DIN].mean(axis=1)) / 2).values; y = D.sig.values; xt = D.mu.values
pl, pc, bs_ = np.zeros(len(D)), np.zeros(len(D)), []
for tr, va in GroupKFold(5).split(D, groups=D.grp):
    b, a = np.polyfit(x[tr], y[tr], 1); pl[va] = a + b * x[va]; pc[va] = y[tr].mean(); bs_.append(b)
el, ec = np.abs(pl - y), np.abs(pc - y); rng = np.random.default_rng(0); sites = D.site.values; us = np.unique(sites); idx = {s: np.where(sites == s)[0] for s in us}; d = []
for _ in range(4000):
    pk = np.concatenate([idx[s] for s in rng.choice(us, len(us))]); d.append(el[pk].mean() - ec[pk].mean())
lo, hi = np.percentile(d, [5, 95]); b_all, a_all = np.polyfit(x, y, 1); bt, at = np.polyfit(xt, y, 1); gain = 1 - el.mean() / ec.mean()
print(f'{len(D)} samples, {len(us)} sites | sorting label: mean {y.mean():.3f}, SD {y.std():.3f} | r(sorting, reader ln size) {np.corrcoef(x, y)[0, 1]:+.2f}, r(sorting, true ln size) {np.corrcoef(xt, y)[0, 1]:+.2f}')
print(f'slope per ln of size: on the reading {b_all:.3f} (folds {np.round(bs_, 3).tolist()}), on the true size {bt:.3f} | median size of the samples {np.exp(np.median(xt)):.2f} mm (10-90 %: {np.exp(np.percentile(xt, 10)):.2f} to {np.exp(np.percentile(xt, 90)):.2f})')
print(f'error of the sorting: constant {ec.mean():.4f}, line {el.mean():.4f}: {100 * gain:+.1f} % | paired site bootstrap of line - constant: 90 % {lo:+.4f} to {hi:+.4f}')
print('GATE', 'PASS' if gain >= 0.08 and hi < 0 else 'FAIL', '(needs at least 8 % and the upper end below 0)')
st = pd.read_csv(os.path.join(CACHE, 'stack_d50_test.csv'), encoding='utf-8').set_index('sample'); RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample'); sands = list(RT.index[RT.sand == 1])
T = pd.DataFrame({'CNN size mm': np.exp(st.loc[sands, 'ens']), 'DINO size mm': np.exp(st.loc[sands, 'dino'])})
for nm, col in (('CNN', 'ens'), ('DINO', 'dino')):
    T[f'sorting {nm}'] = 0.46 + b_all * (st.loc[sands, col] - np.log(0.21))
print(f'the rule that would be offered: sorting = 0.46 + {b_all:.3f} * ln(size / 0.21 mm); the finals use 0.56 for every sand'); pd.set_option('display.width', 200); print(T.round(3).to_string())
