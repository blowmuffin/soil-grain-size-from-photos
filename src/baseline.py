"""Ridge on logit-curve PCA(3) from texture features; LOSO / site / camera-shift CV; writes a submission."""
import os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
sys.path.insert(0, os.path.dirname(__file__))
from common import Y, SUB, COLS, TRAIN_IDS, CACHE, SUBS, emd, fix, site_groups, check_submission

TEX = ['e0', 'e1', 'e2', 'e3', 'e4', 'p0', 'p1', 'p2', 'p3', 'p4', 'centroid', 'ls4', 'ls9', 'ls18', 'ls36', 'grad']
COL = ['sat', 'val']
logit = lambda v: np.log(np.clip(v, .5, 99.5) / (100 - np.clip(v, .5, 99.5)))
expit = lambda z: 100 / (1 + np.exp(-z))


def design(F, scales, colour):
    """Wide per-photo matrix: chosen feature columns at each scale, suffixed by px."""
    cs = TEX + (COL if colour else [])
    parts = [F[F.px == px].set_index('path')[cs].add_suffix(f'@{px}') for px in scales]
    meta = F[F.px == scales[0]].set_index('path')[['sample', 'split', 'cam']]
    return meta.join(pd.concat(parts, axis=1))


def fitpred(a, b, alpha, ncomp=3):
    xs = [c for c in a.columns if '@' in c]
    sc = StandardScaler().fit(a[xs])
    T = logit(Y.loc[a['sample']].values[:, :10]); pca = PCA(ncomp).fit(T)
    r = Ridge(alpha=alpha).fit(sc.transform(a[xs]), pca.transform(T))
    p = expit(pca.inverse_transform(r.predict(sc.transform(b[xs]))))
    return np.column_stack([p, np.full(len(p), 100.)])


def per_sample(b, P):
    """Average photo predictions per sample (in % space), then repair."""
    d = pd.DataFrame(P, index=b['sample'].values)
    return d.groupby(level=0).mean().pipe(lambda m: pd.DataFrame(fix(m.values), index=m.index, columns=COLS))


def cv_groups(X, alpha, groups):
    tr = X[X.split == 'train']; out = {}
    for g in sorted(set(groups.values())):
        held = [s for s in TRAIN_IDS if groups[s] == g]
        a, b = tr[~tr['sample'].isin(held)], tr[tr['sample'].isin(held)]
        pr = per_sample(b, fitpred(a, b, alpha))
        out.update({s: emd(Y.loc[s].values, pr.loc[s].values)[0] for s in held})
    return pd.Series(out)


def cv_camera(X, alpha):
    """LOSO and cross-phone: train on other samples' photos from one phone family, predict the held-out
    sample's photos from the other family (21/24 soils were shot on both phones)."""
    tr = X[X.split == 'train']; fam = tr.cam.str.split().str[0]; out = []
    for s in TRAIN_IDS:
        for c1, c2 in [('Motorola', 'Samsung'), ('Samsung', 'Motorola')]:
            b = tr[(fam == c2) & (tr['sample'] == s)]
            if len(b):
                a = tr[(fam == c1) & (tr['sample'] != s)]
                out.append(emd(Y.loc[s].values, per_sample(b, fitpred(a, b, alpha)).loc[s].values)[0])
    return np.mean(out)


if __name__ == '__main__':
    F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl'))  # our own cache from feats.py, not external data
    loso = {s: i for i, s in enumerate(TRAIN_IDS)}; site = site_groups(); res = []
    for name, scales in [('4.5', [4.5]), ('1.42', [1.42]), ('both', [4.5, 1.42])]:
        for colour in [False, True]:
            X = design(F, scales, colour)
            for alpha in [10, 30, 100, 300]:
                res.append(dict(scales=name, colour=colour, alpha=alpha, LOSO=cv_groups(X, alpha, loso).mean(),
                                site=cv_groups(X, alpha, site).mean(), camera=cv_camera(X, alpha)))
    R = pd.DataFrame(res); R['score'] = R[['site', 'camera']].mean(1)  # pre-declared selection rule
    print(R.round(1).sort_values('score').to_string(index=False))
    # colour excluded: every test soil's saturation lies below the train range (iPhone colour shift)
    best = R[~R.colour].sort_values('score').iloc[0]
    scales = {'4.5': [4.5], '1.42': [1.42], 'both': [4.5, 1.42]}[best.scales]
    X = design(F, scales, best.colour)
    print('per-sample LOSO (best):', cv_groups(X, best.alpha, loso).round(1).sort_values().to_dict())
    tr, te = X[X.split == 'train'], X[X.split == 'test']
    pr = per_sample(te, fitpred(tr, te, best.alpha))
    sub = SUB[['sample_id']].join(pr, on='sample_id').round(4)
    sub[COLS] = fix(sub[COLS].values)
    check_submission(sub)
    tag = f"ridge_{best.scales}_{'col' if best.colour else 'tex'}_a{int(best.alpha)}"
    out = os.path.join(SUBS, f'sub_{tag}.csv'); sub.to_csv(out, index=False)
    print(sub.to_string(index=False)); print('wrote', out)
