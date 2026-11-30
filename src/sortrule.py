"""Sorting of a sand's log-normal as a function of its median size (11-29; PREDICTIONS.md rows 20 and 22).

    sorting(d50) = S_REF + B * (ln d50 - MU_REF)

S_REF, MU_REF  the clean train sands' label (sandprior.CLEAN) under the curve the finals write: the sorting and the
               median that put the label's 0.2 and 0.63 mm values on  f + (P2 - f) * Phi((ln d - mu) / sorting),
               with f = its % < 0.063 mm and P2 = its % < 2 mm (median over the clean sands; there is one).
B              slope of the SandSnap labels' sorting on the readers' out-of-fold ln size.  Per sample: the median over
               tiles of each kernel's out-of-fold reading, the mean over the kernels of a family, the mean of the two
               families.  Ordinary least squares over all samples with a usable label (one curve with reversed
               percentiles has a sorting below 0.05 and is left out).
Grouped cross-validation on SandSnap (EXPERIMENTS.md, 11-29, ledger row 20): error of the sorting 0.0798 with a
constant, 0.0674 with the line.
Used by w4.py sigma=size.  Nothing here reads a test photo or a score; a test sand enters only through its own d50 reading.

python -P src/sortrule.py   prints the three numbers
"""
import os, sys
from statistics import NormalDist
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE  # noqa: E402
from sandprior import CLEAN  # noqa: E402

CNN = ('cnn', 'cnn3', 'cnn4', 'cnn5', 'cnn6', 'cnn7'); DINO = ('dino', 'dino2')   # the kernels behind the columns `ens` and `dino` (cnn_ens.py)


def anchor():
    """(sorting, ln median size) of the clean train sands' label under the finals' curve."""
    z = NormalDist().inv_cdf; s, m = [], []
    for _, r in CLEAN.iterrows():
        z2, z6 = (z((r[c] - r['0.063']) / (r['2'] - r['0.063'])) for c in ('0.2', '0.63'))
        s.append((np.log(0.63) - np.log(0.2)) / (z6 - z2)); m.append(np.log(0.2) - z2 * s[-1])
    return float(np.median(s)), float(np.median(m))


def slope():
    """Change of the SandSnap labels' sorting per ln unit of the readers' out-of-fold size."""
    oof = lambda v: pd.read_csv(os.path.join(CACHE, f'kaggle_{v}', 'oof_14.csv'), encoding='utf-8')
    D = pd.DataFrame({v: oof(v).groupby('sample').mu_p.median() for v in CNN + DINO}).join(oof(CNN[0]).groupby('sample').sig.first()).dropna()
    D = D[D.sig > 0.05]
    x = (D[list(CNN)].mean(axis=1) + D[list(DINO)].mean(axis=1)) / 2
    return float(np.polyfit(x.values, D.sig.values, 1)[0])


def sigma_of(mu):
    """mu: ln d50 (mm) per sand (a Series).  Returns the sorting per sand."""
    s_ref, mu_ref = anchor()
    return s_ref + slope() * (mu - mu_ref)


if __name__ == '__main__':
    s_ref, mu_ref = anchor()
    print(f'level {s_ref:.4f} at a median size of {np.exp(mu_ref):.4f} mm (clean train sands: {len(CLEAN)}); slope {slope():.4f} per ln unit of size')
