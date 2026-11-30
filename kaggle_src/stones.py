"""Stones from zero-shot Segment Anything masks (kernels/soil-stones-sam -> cache/kaggle_sam/masks.csv, photos.csv).
Per soil: area share of the photo covered by stones whose minor axis is >= d mm (Delesse: area share ~ mass share),
d = 6.3, 20, 63. Stone = mask that is convex enough, not a region full of smaller masks, not the dark box rim.
Then, on the gravel-routed TRAIN soils only (leave-one-out): does this predict the sieve label better than the rule
in final.py? Nothing is fitted on test soils.

python -P src/stones.py  -> cache/stones_sam.csv (per soil) + printed LOO table
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE, Y, SUB, TRAIN_IDS  # noqa: E402

D = (6.3, 20.0, 63.0)


def stone_table(sol=0.80, fc=0.30, big=0.35, dark=0.18, axis='minor'):
    M = pd.read_csv(os.path.join(CACHE, 'kaggle_sam', 'masks.csv'), encoding='utf-8')
    P = pd.read_csv(os.path.join(CACHE, 'kaggle_sam', 'photos.csv'), encoding='utf-8').set_index('photo')
    M = M.join(P[['H', 'W', 'R']], on='photo'); npx = M.H * M.W
    ok = (M.solidity >= sol) & (M.frac_cov <= fc) & (M.area <= big * npx) & ~((M.border == 1) & (M.g_mean < dark))
    M = M[ok].assign(b=lambda d: d[axis] / d.R, share=lambda d: d.area / (d.H * d.W))
    out = {}
    for d in D:
        out[f'A{d:g}'] = M[M.b >= d].groupby('photo').share.sum().reindex(P.index).fillna(0)
    T = pd.DataFrame(out).join(P[['sample', 'split']])
    return T.groupby('sample')[[f'A{d:g}' for d in D]].mean(), T


def loo(x, y):
    """Leave-one-out prediction of y from x (line), and from the mean."""
    p, c = np.zeros(len(y)), np.zeros(len(y))
    for i in range(len(y)):
        k = np.arange(len(y)) != i; a, b = np.polyfit(x[k], y[k], 1); p[i] = a * x[i] + b; c[i] = y[k].mean()
    return p, c


def sam_lines(ids, axis='minor'):
    """% finer than 6.3 / 20 mm for soils ids from the stone-cover lines fitted on the gravel-routed TRAIN soils.
    axis='major': stones counted by their long axis (a partly buried stone shows less than its sieve size)."""
    from final import oof, SANDY
    from baseline import design
    X = design(pd.read_pickle(os.path.join(CACHE, 'feats.pkl')), [1.42], False); Po = oof(X, {s: s for s in TRAIN_IDS})
    gr = [s for s in TRAIN_IDS if Po.at[s, '2'] < SANDY]; S = 100 * stone_table(axis=axis)[0]; out = {}
    for col, a in (('6.3', 'A6.3'), ('20', 'A20')):
        k = np.polyfit(S.loc[gr, a], 100 - Y.loc[gr, col], 1); out[col] = (100 - (k[0] * S.loc[ids, a] + k[1])).clip(0, 100)
    return pd.DataFrame(out)


if __name__ == '__main__':
    S, _ = stone_table(); S.to_csv(os.path.join(CACHE, 'stones_sam.csv'), encoding='utf-8')
    g = [s for s in TRAIN_IDS if Y.at[s, '2'] < 80]          # true gravels (train labels)
    T = (100 * S.loc[g]).join(100 - Y.loc[g, ['6.3', '20', '63']].rename(columns=lambda c: 'true>' + c)).sort_values('A20')
    pd.set_option('display.width', 200); print(T.round(1).to_string())
    for d, c in ((6.3, '6.3'), (20.0, '20')):
        x, y = 100 * S.loc[g, f'A{d:g}'].values, 100 - Y.loc[g, c].values
        p, m = loo(x, y); print(f'> {c} mm: LOO MAE line {np.abs(p - y).mean():.2f} | mean {np.abs(m - y).mean():.2f} | r {np.corrcoef(x, y)[0, 1]:.2f} | fit {np.polyfit(x, y, 1).round(2)}')
    print((100 * S.loc[SUB.sample_id]).round(1).to_string())
