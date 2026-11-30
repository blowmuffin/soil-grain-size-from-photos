"""Second sand route: ridge on 2-parameter Weibull curve parameters (ln b, c) from the same texture features.

A Weibull curve is single-peaked, the shape clean sands have; logit-PCA(3) can only draw shapes like the (silty)
training curves. python -P src/weibull.py -> CV table (all soils / sandy soils, and 50/50 with logit-PCA)
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from common import Y, COLS, X_MM, TRAIN_IDS, CACHE, emd, fix, site_groups
from baseline import design, per_sample


def weib(lnb, c):
    return 100.0 * (1.0 - np.exp(-np.power(X_MM[None, :] / np.exp(np.atleast_1d(lnb))[:, None], np.atleast_1d(np.maximum(c, 0.05))[:, None])))


def fit_weibull(curve):
    """(ln b, c) minimising the metric to one training curve: coarse grid, then Nelder-Mead."""
    lb, cc = np.meshgrid(np.linspace(np.log(1e-3), np.log(2e3), 120), np.linspace(0.08, 3.0, 100), indexing='ij')
    G = np.column_stack([lb.ravel(), cc.ravel()]); e = emd(curve, weib(G[:, 0], G[:, 1])); j = int(np.argmin(e))
    r = minimize(lambda p: emd(curve, weib(p[0], p[1]))[0], G[j], method='Nelder-Mead')
    return (r.x[0], max(r.x[1], 0.05)) if r.fun < e[j] else tuple(G[j])


PAR = pd.DataFrame([fit_weibull(Y.loc[s].values) for s in TRAIN_IDS], index=TRAIN_IDS, columns=['lnb', 'c'])


def fitpred_wb(a, b, alpha):
    xs = [c for c in a.columns if '@' in c]; sc = StandardScaler().fit(a[xs])
    r = Ridge(alpha=alpha).fit(sc.transform(a[xs]), PAR.loc[a['sample']].values)
    p = r.predict(sc.transform(b[xs]))
    out = weib(p[:, 0], p[:, 1]); out[:, -1] = 100.0
    return out


def oof_wb(X, groups, alpha, train_mask=None):
    """Out-of-fold Weibull-route curves per training soil. train_mask: optional set of soils allowed in fitting."""
    tr = X[X.split == 'train']; out = []
    for g in sorted(set(groups.values())):
        held = [s for s in TRAIN_IDS if groups[s] == g]
        a = tr[~tr['sample'].isin(held)]
        if train_mask is not None:
            a = a[a['sample'].isin(train_mask)]
        b = tr[tr['sample'].isin(held)]
        out.append(per_sample(b, fitpred_wb(a, b, alpha)))
    return pd.concat(out).loc[TRAIN_IDS]


if __name__ == '__main__':
    assert emd(Y.values, weib(PAR.lnb.values, PAR.c.values)).mean() < 20, 'Weibull fits to labels are poor'
    print('Weibull fit EMD to labels (floor of this route):', emd(Y.values, weib(PAR.lnb.values, PAR.c.values)).round(1).mean().round(2))
    from final import oof
    F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl'))  # own cache
    loso = {s: s for s in TRAIN_IDS}; site = site_groups()
    sandy = Y.index[Y['2'] >= 80]; yv = Y.loc[TRAIN_IDS].values
    X142 = design(F, [1.42], False)
    base = {n: oof(X142, g) for n, g in (('LOSO', loso), ('site', site))}
    rows = []
    for scl in ([1.42], [4.5], [4.5, 1.42]):
        X = design(F, scl, False)
        for alpha in (30, 100, 300):
            for mask_name, mask in (('all', None), ('sandy', set(sandy))):
                r = dict(scales='+'.join(map(str, scl)), alpha=alpha, fit_on=mask_name)
                for n, g in (('LOSO', loso), ('site', site)):
                    P = oof_wb(X, g, alpha, mask)
                    e = pd.Series(emd(yv, P[COLS].values), index=TRAIN_IDS)
                    avg = pd.DataFrame(fix(0.5 * P[COLS].values + 0.5 * base[n][COLS].values), index=TRAIN_IDS)
                    ea = pd.Series(emd(yv, avg.values), index=TRAIN_IDS)
                    r[f'{n}_sand'] = e[sandy].mean(); r[f'{n}_sand_5050'] = ea[sandy].mean()
                    if mask is None: r[f'{n}_all'] = e.mean()
                rows.append(r)
    eb = {n: pd.Series(emd(yv, base[n][COLS].values), index=TRAIN_IDS)[sandy].mean() for n in base}
    print('logit-PCA ridge @1.42 a30 on sandy soils: LOSO %.2f site %.2f' % (eb['LOSO'], eb['site']))
    pd.set_option('display.width', 200); print(pd.DataFrame(rows).round(2).to_string(index=False))
