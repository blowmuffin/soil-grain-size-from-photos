"""Brainstorm of 11-29, idea "read each sand's sorting from the photo": a ridge on the frozen DINOv2 features (cached by
kernel soil-sand-dinofeat) for the SandSnap sorting label (slope of ln-percentiles on probit z, the same quantity the
finals fix at 0.56).  The label does not change with zoom, so every zoom copy of a tile keeps it.  Diagnostic only.
Questions: does it have skill across sites (GroupKFold as in the d50 kernels)?  What range does it give for the seven
sand-routed test soils, whose value in the finals (0.56) lies about two standard deviations above the SandSnap mean?
python -P research/scripts_2026-11-29/sigma_reader.py
"""
import json, os
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); CACHE = os.path.join(ROOT, 'cache'); D = os.path.join(CACHE, 'kaggle_dinofeat')
d = pd.read_csv(os.path.join(D, 'ss_index.csv')); cw = pd.read_csv(os.path.join(D, 'comp_index.csv')); ZS = json.load(open(os.path.join(D, 'zooms.json')))['ss']; z1 = ZS.index(1.0)
ok = (d.sig > 0.05).values   # one SandSnap curve has reversed percentiles (negative slope): left out of training and scoring
GRID = np.logspace(0, 5, 11)


def path(Xtr, ytr, Xte):
    m, s = Xtr.mean(0), Xtr.std(0); s[s == 0] = 1; Z = (Xtr - m) / s; ym = ytr.mean(); lam, Q = np.linalg.eigh(Z.T @ Z); b = Q.T @ (Z.T @ (ytr - ym)); T = ((Xte - m) / s) @ Q
    return np.stack([T @ (b / (lam + a)) + ym for a in GRID])


def table(A, idx):
    k = [(i, j) for i in idx for j in range(len(ZS)) if np.isfinite(A[i, j, 0])]
    return np.stack([A[i, j] for i, j in k]).astype(np.float64), np.array([d.sig[i] for i, _ in k])


RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample'); sands = list(RT.index[RT.sand == 1]); out, test = {}, {}
S = d[ok].groupby('sample').agg(sig=('sig', 'first'), mu=('mu', 'first'))
print(f'SandSnap sorting label: {len(S)} samples, mean {S.sig.mean():.3f}, SD {S.sig.std():.3f}, range {S.sig.min():.2f} to {S.sig.max():.2f}; share of samples at or above 0.56: {100 * (S.sig >= 0.56).mean():.0f} %; correlation with ln d50 {np.corrcoef(S.sig, S.mu)[0, 1]:+.2f}')
for arch in ('dinov2_vits14', 'dinov2_vitb14'):
    A = np.load(os.path.join(D, f'ss_{arch}.npy')); B = np.load(os.path.join(D, f'comp_{arch}.npy')); idx = np.where(ok)[0]; P = np.zeros((len(GRID), len(d))); base = np.zeros(len(d))
    for tr, va in GroupKFold(5).split(idx, groups=d.grp.values[idx]):
        P[:, idx[va]] = path(*table(A, idx[tr]), A[idx[va], z1].astype(np.float64)); base[idx[va]] = d.sig.values[idx[tr]].mean()
    sc = []
    for k in range(len(GRID)):
        o = pd.DataFrame({'s': d['sample'].values[idx], 'p': P[k, idx], 'y': d.sig.values[idx]}).groupby('s').agg(p=('p', 'median'), y=('y', 'first')); sc.append(float((o.p - o.y).abs().mean()))
    k = int(np.argmin(sc)); o = pd.DataFrame({'s': d['sample'].values[idx], 'p': P[k, idx], 'y': d.sig.values[idx], 'c': base[idx]}).groupby('s').agg(p=('p', 'median'), y=('y', 'first'), c=('c', 'mean'))
    hi = o[o.y >= 0.5]
    print(f'{arch}: best strength {GRID[k]:.0f} (chosen on the same folds, so slightly optimistic) | MAE {sc[k]:.4f} against a constant {float((o.c - o.y).abs().mean()):.4f} | r {np.corrcoef(o.p, o.y)[0, 1]:.2f} | slope of reading on truth {np.polyfit(o.y, o.p, 1)[0]:.2f} | the {len(hi)} samples with truth >= 0.5: mean truth {hi.y.mean():.2f}, mean reading {hi.p.mean():.2f}')
    out[arch] = o.p
    Pc = path(*table(A, idx), B[:, 0].astype(np.float64))[k]; c = cw.assign(p=Pc); c = c[c.split == 'test']; test[arch] = c.groupby('sample').p.median().reindex(sands)
T = pd.DataFrame(test); T['mean of both'] = T.mean(axis=1); T['ratio to the mean of the seven'] = T['mean of both'] / T['mean of both'].mean(); T['0.56 x ratio'] = 0.56 * T['ratio to the mean of the seven']
pd.set_option('display.width', 200); print('sand-routed test soils, sorting as the reader gives it (the finals use 0.56 for all):'); print(T.round(3).to_string())
o2 = pd.concat(out, axis=1).mean(axis=1); print(f'both backbones averaged: r {np.corrcoef(o2, S.sig.reindex(o2.index))[0, 1]:.2f}, MAE {float((o2 - S.sig.reindex(o2.index)).abs().mean()):.4f}')
T.to_csv(os.path.join(CACHE, 'sigma_reader_test.csv'))
