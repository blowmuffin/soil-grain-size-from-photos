"""Clean-sand fines prior as post-processing.

Rule (all thresholds fixed from training labels, no test-photo judgement):
- sand-like: predicted % < 2 mm >= SAND_2MM (85, the train definition of a sandy soil).
- fines (< 0.063 mm) set to the median fines of the train clean sands (>= 85 % < 2 mm and <= 10 % < 0.063 mm:
  H616 only, 2.78 %); the finer columns are scaled by the same factor.
- 0.2 mm re-interpolated linearly in log(d) between 0.063 and 0.63 mm (reproduces H616: 50 vs 48 true).
Texture features cannot tell clean from silty sands (Spearman ~0 with fines among sandy train soils),
so this is a bet, hedged by keeping a no-prior final.
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import Y, COLS, TRAIN_IDS, CACHE, SUBS, emd, fix, check_submission

SAND_2MM = 85.0
CLEAN = Y[(Y['2'] >= SAND_2MM) & (Y['0.063'] <= 10)]
CLEAN_FINES = float(CLEAN['0.063'].median())
FINER = ['0.002', '0.0063', '0.02', '0.063']
W02 = np.log10(0.2 / 0.063) / np.log10(0.63 / 0.063)


def apply_prior(P):
    """P: DataFrame (samples x COLS) of valid curves. Returns (new P, list of sand-like ids)."""
    P = P.copy(); sand = P.index[P['2'] >= SAND_2MM].tolist()
    for s in sand:
        r = CLEAN_FINES / max(P.at[s, '0.063'], 1e-6)
        if r < 1:
            P.loc[s, FINER] *= r
        P.at[s, '0.2'] = P.at[s, '0.063'] + (P.at[s, '0.63'] - P.at[s, '0.063']) * W02
    P[COLS] = fix(P[COLS].values)
    return P, sand


if __name__ == '__main__':
    from baseline import design, fitpred, per_sample
    F = pd.read_pickle(os.path.join(CACHE, 'feats.pkl'))  # own cache from feats.py
    X = design(F, [1.42], False); tr = X[X.split == 'train']
    P = pd.concat([per_sample(tr[tr['sample'] == s], fitpred(tr[tr['sample'] != s], tr[tr['sample'] == s], 30))
                   for s in TRAIN_IDS])
    Q, sand = apply_prior(P)
    e0 = pd.Series(emd(Y.loc[P.index].values, P.values), P.index)
    e1 = pd.Series(emd(Y.loc[Q.index].values, Q.values), Q.index)
    print(f'clean train sands: {CLEAN.index.tolist()} -> fines {CLEAN_FINES:.2f}%')
    print(f'LOSO sand-like (pred >= {SAND_2MM}% < 2 mm): {sand}')
    print(pd.DataFrame({'true_fines': Y.loc[sand, '0.063'], 'pred_fines': P.loc[sand, '0.063'],
                        'emd_no_prior': e0[sand], 'emd_prior': e1[sand]}).round(1).to_string())
    print(f'LOSO mean: no prior {e0.mean():.2f} | prior {e1.mean():.2f}  (cost if test sands were like train sands)')
    # the bet's upside: the one clean sand
    print(f'H616 alone: {e0["H616"]:.1f} -> {e1["H616"]:.1f}')

    base = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SUBS, 'sub_ridge_1.42_tex_a30.csv')
    sub = pd.read_csv(base)
    T, tsand = apply_prior(sub.set_index('sample_id')[COLS])
    out = T.reset_index().round(4); out[COLS] = fix(out[COLS].values)
    check_submission(out)
    path = base.replace('.csv', '_sandprior.csv'); out.to_csv(path, index=False)
    print('test sand-like:', tsand); print(out.to_string(index=False)); print('wrote', path)
