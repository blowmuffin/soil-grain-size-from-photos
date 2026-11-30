"""Hedge route for sand d50 (second final): the CNN reading corrected by its own response to poorly sorted sand.
Source = code only: kernels/soil-sand-cnn v2 rendered synthetic sands with known d50 at sigma 0.56 (H616's sorting)
and predicted them with the SandSnap CNN (cache/kaggle_cnn_v2/synth_pred_14.csv). In poorly sorted sand the coarse
grains dominate the surface, so the CNN reads coarse; this inverts that response (monotone, log-linear, extrapolated
below the grid with the first segment's slope, floored at 0.15 mm). Nothing from the public leaderboard is used.
Adds columns syn (corrected CNN) and wsyn (geometric mean of syn and the calibrated watershed) to cache/stack_d50_test.csv.

python -P src/synth_corr.py
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE  # noqa: E402

if __name__ == '__main__':
    S = pd.read_csv(os.path.join(CACHE, 'kaggle_cnn_v2', 'synth_pred_14.csv'), encoding='utf-8')
    g = S[np.isclose(S.sig, 0.56)].groupby('d50').mu_p.mean().sort_index()
    x, y = np.maximum.accumulate(g.values), np.log(g.index.values)        # reading (ln) -> truth (ln)
    print('synthetic sigma 0.56: true d50', g.index.values, '-> CNN reads', np.exp(x).round(3))
    def inv(m):
        lo = y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (m - x[0])
        return np.maximum(np.where(m < x[0], lo, np.interp(m, x, y)), np.log(0.15))
    p = os.path.join(CACHE, 'stack_d50_test.csv'); T = pd.read_csv(p, encoding='utf-8').set_index('sample')
    T['syn'] = inv(T.cnn.values); T['wsyn'] = (T.syn + T.ws) / 2; T.to_csv(p, encoding='utf-8')
    print(np.exp(T[['cnn', 'ws', 'syn', 'wsyn']]).round(3).to_string())
