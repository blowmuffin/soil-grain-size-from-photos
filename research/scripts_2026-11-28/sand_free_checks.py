"""Free checks on SandSnap out-of-fold predictions: can the grain-size reading of the sands be improved without new
training? (11-28, deep audit.) Diagnostic only; nothing here writes a submission file.
E1 stacking of the eight models, weights fitted with sites held out;  E2 how tiles are pooled into a sample;
E3 zoom test-time averaging for the DINO family;  E4 does a per-sample predicted sorting beat a constant one.
python -P research/scripts_2026-11-28/sand_free_checks.py -> cache/sand_free_checks.csv
"""
import os, sys
from math import erf, sqrt
import numpy as np, pandas as pd
from scipy.optimize import nnls
sys.path.insert(0, 'src')
from common import CACHE

CNN = ['cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7']; DINO = ['dino', 'dino2']; ALL = CNN + DINO
O = {v: pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv')) for v in ALL}
med = pd.DataFrame({v: O[v].groupby('sample').mu_p.median() for v in ALL})
mean = pd.DataFrame({v: O[v].groupby('sample').mu_p.mean() for v in ALL})
g0 = O['cnn3'].groupby('sample').agg(mu=('mu', 'first'), sig=('sig', 'first'), site=('site', 'first'))
D = med.join(g0).dropna(); y = D.mu.values; sites = D.site.values
mae = lambda p: float(np.abs(p - y).mean())
res = {}
res['CNN family (mean of 6)'] = mae(D[CNN].mean(axis=1)); res['DINO family (mean of 2)'] = mae(D[DINO].mean(axis=1))
res['mean of the two families (ens2)'] = mae((D[CNN].mean(axis=1) + D[DINO].mean(axis=1)) / 2); res['mean of all 8'] = mae(D[ALL].mean(axis=1))
res['median of all 8'] = mae(D[ALL].median(axis=1))
for v in ALL:
    res[f'single {v}'] = mae(D[v])

# E1: weights (non-negative, sum 1, plus an offset) fitted with whole sites held out
us = np.unique(sites); p_st = np.zeros(len(D)); p_lin = np.zeros(len(D)); W = []
for s in us:
    te = sites == s; tr = ~te; X = D[ALL].values
    w, _ = nnls(np.c_[X[tr], np.ones(tr.sum()) * 0], y[tr]); w = w[:-1]; w = w / w.sum() if w.sum() > 0 else np.ones(len(ALL)) / len(ALL)
    b = (y[tr] - X[tr] @ w).mean(); p_st[te] = X[te] @ w + b; W.append(w)
    f = np.c_[D[CNN].mean(axis=1).values, D[DINO].mean(axis=1).values]; k = np.linalg.lstsq(np.c_[f[tr], np.ones(tr.sum())], y[tr], rcond=None)[0]; p_lin[te] = np.c_[f[te], np.ones(te.sum())] @ k
res['E1 stack of 8, weights with sites held out'] = mae(p_st); res['E1 line on the two family means, sites held out'] = mae(p_lin)
Wm = np.mean(W, 0)

# E2: pooling of tiles
Dm = mean.join(g0).dropna()
res['E2 CNN family, mean over tiles instead of median'] = float(np.abs(Dm[CNN].mean(axis=1) - Dm.mu).mean())
res['E2 DINO family, mean over tiles instead of median'] = float(np.abs(Dm[DINO].mean(axis=1) - Dm.mu).mean())

# E3: zoom averaging for DINO (ViT-S kernel has the zoomed out-of-fold predictions)
z = pd.read_csv(os.path.join(CACHE, 'kaggle_dino', 'zoom.csv')); z = z[z.src == 'ss'].drop(columns='sample'); o = O['dino'][['key', 'sample', 'mu']]
z = z.merge(o, on='key'); z['back'] = z.mu_p - np.log(z.zoom)                    # zoomed prediction mapped back to zoom 1
tile = z.groupby('key').agg(base=('mu_p1', 'first'), back=('back', 'mean'), n=('back', 'size'), sample=('sample', 'first'), mu=('mu', 'first'))
tile['tta'] = (tile.base + tile.back * tile.n) / (1 + tile.n)
s3 = tile.groupby('sample').agg(base=('base', 'median'), tta=('tta', 'median'), mu=('mu', 'first'))
res['E3 ViT-S alone, same tiles, no zoom averaging'] = float(np.abs(s3.base - s3.mu).mean()); res['E3 ViT-S alone, with zoom averaging (0.7, 1, 1.4)'] = float(np.abs(s3.tta - s3.mu).mean())

# E4: sorting. Curve error at 0.2 and 0.63 mm (sand fraction 0-100) with the true d50 replaced by the CNN reading
Phi = np.vectorize(lambda t: 0.5 * (1 + erf(t / sqrt(2))))
sg = pd.DataFrame({v: O[v].groupby('sample').sig_p.median() for v in CNN}).mean(axis=1).reindex(D.index).values
mu_hat = D[CNN].mean(axis=1).values; sig_t = D.sig.values
F = lambda m, s: np.c_[[100 * Phi((np.log(dd) - m) / s) for dd in (0.063, 0.2, 0.63, 2.0)]].T
T_ = F(y, sig_t); w4 = np.array([0.5, 0.5, 0.5, 0.5])                           # each column weighs ~0.5 in the metric
err = lambda P_: float((np.abs(P_ - T_) * w4).sum(1).mean())
k = np.polyfit(sg, sig_t, 1)
cal = np.zeros(len(D))
for s in us:
    te = sites == s; kk = np.polyfit(sg[~te], sig_t[~te], 1); cal[te] = kk[0] * sg[te] + kk[1]
res['E4 curve error: CNN d50 + constant sorting (SandSnap median)'] = err(F(mu_hat, np.full(len(D), np.median(sig_t))))
res['E4 curve error: CNN d50 + CNN sorting as read'] = err(F(mu_hat, sg))
res['E4 curve error: CNN d50 + CNN sorting recalibrated (sites held out)'] = err(F(mu_hat, np.clip(cal, 0.1, 1.2)))
res['E4 curve error: CNN d50 + TRUE sorting (upper bound)'] = err(F(mu_hat, sig_t))
res['E4 curve error: TRUE d50 + constant sorting'] = err(F(y, np.full(len(D), np.median(sig_t))))

R = pd.Series(res); R.to_csv(os.path.join(CACHE, 'sand_free_checks.csv'), header=['value'])
print(f'n = {len(D)} samples, {len(us)} sites. E1-E3: MAE of ln d50 (lower is better). E4: curve error in metric points on the sand fraction.')
print(R.round(4).to_string())
print('E1 mean weights:', dict(zip(ALL, np.round(Wm, 2))))
print(f'E4: true sorting range {sig_t.min():.2f}-{sig_t.max():.2f} (median {np.median(sig_t):.2f}); CNN sorting vs truth r = {np.corrcoef(sg, sig_t)[0, 1]:.2f}, line truth = {k[0]:.2f} x read + {k[1]:.2f}')
