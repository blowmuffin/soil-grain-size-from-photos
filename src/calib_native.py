"""Calibrated-watershed route (PLAN.md W3): map the native watershed readings to sieve truth on SandSnap, apply to
the test sands. Readings come from the SAME code on both sides (stereo.segment_multiscale 8/2.5/0.8/0.25,
cumulative_ms, whole-tile cov_gt0.63): SandSnap via kernels/soil-sand-native, test via cache/stereo_{14,19.5}_test_*.
Median (L1) linear regression, GroupKFold by SandSnap site, compared with the constant (median) predictor.

python -P src/calib_native.py [native_summary.csv]  -> cache/calib_native_test.csv + printed CV table
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE  # noqa: E402

FEATS = {'st14': ['st_14'], 'st14+ub14': ['st_14', 'ub_14'], 'E': ['E'], 'st14+st19.5+ub14': ['st_14', 'st_19.5', 'ub_14']}


def test_readings():
    T = pd.concat([pd.read_pickle(os.path.join(CACHE, f'stereo_{r}_test_8-2.5-0.8-0.25.pkl')).assign(R=r) for r in (14, 19.5)])  # own caches
    T['ub'] = 100 - 100 * T['cov_gt0.63']
    g = T.groupby(['sample', 'R']).agg(st=('st_0.63', 'mean'), ub=('ub', 'mean'), h=('ppm', lambda x: (1 / x).mean())).unstack('R')
    g.columns = [f'{c}_{r:g}' for c, r in g.columns]
    g['E'] = np.minimum(100, g['st_19.5'] + (g['st_19.5'] - g['st_14']) / (g['h_14'] - g['h_19.5']) * g['h_19.5'])
    return g


def fit(X, y):
    return QuantileRegressor(quantile=0.5, alpha=0.0, solver='highs').fit(X, y)


if __name__ == '__main__':
    S = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(CACHE, 'kaggle_native', 'native_summary.csv'), encoding='utf-8').dropna(subset=['st_14', 'st_19.5'])
    te = test_readings(); RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample')   # router decision from final.py (no threshold read off the test readings)
    sand = te.index[te.index.isin(RT.index[RT.sand == 1])]
    k = min(5, S.site.nunique()); gkf = GroupKFold(k); out = {}
    for tgt in ('mu', 'F0p63', 'F0p2'):   # mu = ln d50 first: F063 saturates at 98-100 on SandSnap (advisor 11-26)
        y = S[tgt].values; base = np.abs(y - np.median(y)).mean()
        print(f'{tgt}: n={len(S)} sites={S.site.nunique()} constant MAE {base:.1f} (median {np.median(y):.1f})')
        for name, cols in FEATS.items():
            X = S[cols].values; oof = np.zeros(len(y))
            for tr, va in gkf.split(X, y, S.site):
                oof[va] = fit(X[tr], y[tr]).predict(X[va])
            lo, hi = (-5, 5) if tgt == 'mu' else (0, 100)
            oof = np.clip(oof, lo, hi); m = fit(X, y); Xt = te.loc[sand, cols]
            inside = ((Xt >= S[cols].min()) & (Xt <= S[cols].max())).all(axis=1)
            pt = np.clip(m.predict(Xt.values), lo, hi)
            out[('d50' if tgt == 'mu' else tgt, name)] = pd.Series(np.exp(pt) if tgt == 'mu' else pt, index=sand)
            print(f'  {name:18s} CV MAE {np.abs(oof - y).mean():6.3f}  coef {np.round(m.coef_, 2)} b {m.intercept_:.1f}  test inside range {inside.sum()}/{len(sand)}')
    R = pd.DataFrame(out); R.columns = [f'{a}|{b}' for a, b in R.columns]
    R = te.loc[sand, ['st_14', 'st_19.5', 'ub_14', 'E']].join(R.round(2)); R.to_csv(os.path.join(CACHE, 'calib_native_test.csv'))
    print(R.filter(regex='d50').round(3).to_string())
