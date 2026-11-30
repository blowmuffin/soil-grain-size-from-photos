"""Ledger row 14 (insight CM-4 of the 11-28 sweep): the DINO ridge strength is chosen by leave-one-row-out (GCV) over
near-duplicate rows (5 zoom copies of each tile, about 15 tiles per sample).  One alternative, fixed before the result:
the strength chosen by GroupKFold(5) over the sample groups inside each training fold, grid 10^0 .. 10^6 (19 values),
criterion = the gate's own statistic (MAE over samples of the median tile reading at zoom 1).
Reads the features of kernel soil-sand-dinofeat (cache/kaggle_dinofeat); everything else as in the kernels
(same tiles, zooms, outer GroupKFold(5) by the same groups).  Diagnostic only; writes cache/dino_ridge_gate.csv.

Gate (PREDICTIONS.md row 14): family MAE (mean of ViT-S and ViT-B per sample) improves by at least 0.010 ln AND the
paired bootstrap over sites (4000 draws, seed 0) of MAE(new) - MAE(old) has its 90 % interval below 0.
python -P research/scripts_2026-11-29/dino_ridge_gate.py
"""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); CACHE = os.path.join(ROOT, 'cache'); D = os.path.join(CACHE, 'kaggle_dinofeat')
ARCH = {'dinov2_vits14': 'dino', 'dinov2_vitb14': 'dino2'}; GRID = np.logspace(0, 6, 19); ZT = (0.7, 0.84, 1.0, 1.19, 1.4)
d = pd.read_csv(os.path.join(D, 'ss_index.csv')); cw = pd.read_csv(os.path.join(D, 'comp_index.csv')); ZS = json.load(open(os.path.join(D, 'zooms.json')))['ss']
zt = [ZS.index(z) for z in ZT]; z1 = ZS.index(1.0); t0 = time.time()


def table(A, idx):
    k = [(i, j) for i in idx for j in zt if np.isfinite(A[i, j, 0])]
    return np.stack([A[i, j] for i, j in k]).astype(np.float64), np.array([d.mu[i] + np.log(ZS[j]) for i, j in k])


def path(Xtr, ytr, Xte):
    """Ridge on standardised features for every strength of GRID at once: predictions (len(GRID), len(Xte))."""
    m, s = Xtr.mean(0), Xtr.std(0); s[s == 0] = 1; Z = (Xtr - m) / s; ym = ytr.mean()
    lam, Q = np.linalg.eigh(Z.T @ Z); b = Q.T @ (Z.T @ (ytr - ym)); T = ((Xte - m) / s) @ Q
    return np.stack([T @ (b / (lam + a)) + ym for a in GRID])


def sample_mae(pred, idx):
    o = pd.DataFrame({'s': d['sample'].values[idx], 'p': pred, 'y': d.mu.values[idx]}).groupby('s').agg(p=('p', 'median'), y=('y', 'first'))
    return float((o.p - o.y).abs().mean())


def pick(A, tr):
    """Strength for the tiles tr: inner GroupKFold(5) by sample group, the gate's statistic on the inner held-out tiles."""
    tr = np.asarray(tr); P = np.zeros((len(GRID), len(tr)))
    for a, b in GroupKFold(5).split(tr, groups=d.grp.values[tr]):
        P[:, b] = path(*table(A, tr[a]), A[tr[b], z1].astype(np.float64))
    sc = [sample_mae(P[k], tr) for k in range(len(GRID))]
    return int(np.argmin(sc)), sc


res, rows, test = {}, [], {}
RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample'); sands = list(RT.index[RT.sand == 1])
for arch, old in ARCH.items():
    A = np.load(os.path.join(D, f'ss_{arch}.npy')); B = np.load(os.path.join(D, f'comp_{arch}.npy'))
    oof_g, oof_n, fixed = np.zeros(len(d)), np.zeros(len(d)), np.zeros((len(GRID), len(d))); al_g, al_n = [], []
    for f, (tr, va) in enumerate(GroupKFold(5).split(d, groups=d.grp)):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 13))).fit(*table(A, tr)); oof_g[va] = m.predict(A[va, z1]); al_g.append(float(m[-1].alpha_))
        k, _ = pick(A, tr); P = path(*table(A, tr), A[va, z1].astype(np.float64)); oof_n[va] = P[k]; fixed[:, va] = P; al_n.append(float(GRID[k]))
        print(f'{arch} fold {f}: row-wise strength {al_g[-1]:.0f}, grouped strength {al_n[-1]:.0f}, {time.time() - t0:.0f}s', flush=True)
    ko = pd.read_csv(os.path.join(CACHE, f'kaggle_{old}', 'oof_14.csv')).set_index('key').mu_p.reindex(d.key).values
    print(f'{arch}: row-wise fit here against the kernel output cache/kaggle_{old}/oof_14.csv: max abs difference {np.nanmax(np.abs(ko - oof_g)):.4f} ln')
    res[arch] = dict(gcv=oof_g, grp=oof_n)
    rows.append(dict(model=arch, mae_rowwise=sample_mae(oof_g, np.arange(len(d))), mae_grouped=sample_mae(oof_n, np.arange(len(d))), strengths_rowwise=al_g, strengths_grouped=al_n))
    print(f'{arch}: MAE for one fixed strength in every fold (not nested, for the shape only):', {f'{a:.0f}': round(sample_mae(fixed[k], np.arange(len(d))), 4) for k, a in enumerate(GRID)})
    kall, _ = pick(A, np.arange(len(d))); Pc = path(*table(A, np.arange(len(d))), B[:, 0].astype(np.float64))[kall]
    c = cw.assign(mu_new=Pc); c = c[c.split == 'test']; test[arch] = c.groupby('sample').mu_new.median().reindex(sands); rows[-1]['strength_all'] = float(GRID[kall])
S = d.groupby('sample').agg(mu=('mu', 'first'), site=('site', 'first')); med = lambda v: pd.Series(v, index=d['sample'].values).groupby(level=0).median().reindex(S.index)
prod = np.abs(np.mean([pd.read_csv(os.path.join(CACHE, f'kaggle_{o}', 'oof_14.csv')).groupby('sample').mu_p.median().reindex(S.index).values for o in ARCH.values()], axis=0) - S.mu.values)   # the readings the finals use (kernel fit, single precision)
exact = np.abs(np.mean([med(res[a]['gcv']).values for a in ARCH], axis=0) - S.mu.values); old = prod; new = np.abs(np.mean([med(res[a]['grp']).values for a in ARCH], axis=0) - S.mu.values)
rng = np.random.default_rng(0); us = S.site.unique(); idx = {s: np.where(S.site.values == s)[0] for s in us}; diff = []
for _ in range(4000):
    pk = np.concatenate([idx[s] for s in rng.choice(us, len(us))]); diff.append(new[pk].mean() - old[pk].mean())
lo, hi = np.percentile(diff, [5, 95]); gain = old.mean() - new.mean()
T = pd.DataFrame(rows); pd.set_option('display.width', 250); print(T.round(4).to_string(index=False))
print(f'family, exact double-precision re-fit of the row-wise choice (not what the finals use): {exact.mean():.4f}')
print(f'family (mean of the two backbones), {len(S)} samples, {len(us)} sites: MAE of the production readings {old.mean():.4f} -> grouped {new.mean():.4f}; gain {gain:+.4f} ln; paired site bootstrap of new - old: 90 % {lo:+.4f} to {hi:+.4f}')
print('GATE', 'PASS' if gain >= 0.010 and hi < 0 else 'FAIL', '(needs gain >= 0.010 and the upper end below 0)')
st = pd.read_csv(os.path.join(CACHE, 'stack_d50_test.csv'), encoding='utf-8').set_index('sample')
R = pd.DataFrame({'ens (CNN family)': np.exp(st.loc[sands, 'ens']), 'dino now': np.exp(st.loc[sands, 'dino']), 'dino grouped': np.exp(pd.DataFrame(test).mean(axis=1)), 'ViT-S grouped': np.exp(test['dinov2_vits14']), 'ViT-B grouped': np.exp(test['dinov2_vitb14'])})
R['shift ln'] = np.log(R['dino grouped'] / R['dino now']); print('sand-routed test soils, d50 in mm:'); print(R.round(3).to_string())
T.assign(family_old=old.mean(), family_new=new.mean(), gain=gain, lo90=lo, hi90=hi).to_csv(os.path.join(CACHE, 'dino_ridge_gate.csv'), index=False); R.to_csv(os.path.join(CACHE, 'dino_ridge_test.csv'))
