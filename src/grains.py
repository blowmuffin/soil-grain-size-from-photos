"""Grain sizes from zero-shot Segment Anything masks (kernels/soil-grains-sam -> cache/kaggle_grains): does it measure
d50 and SORTING of sands? Per crop: percentiles of the grain minor axis from the histograms (filter x weighting),
per sample: median over crops. Calibration on SandSnap sieve truth, GroupKFold by site, L1 line in log space; then the
test sands. Check of the result against the public-sand read (EXPERIMENTS 'PUBLIC SET IDENTIFIED') is printed, not fitted.

python -P src/grains.py [dir=cache/kaggle_grains]  -> cache/grains_test.csv
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE  # noqa: E402


def pct(h, edges, qs=(16, 50, 84)):
    c = np.cumsum(h, -1); c = c / np.maximum(c[..., -1:], 1e-9); le = np.log(edges[1:])
    return np.stack([np.array([np.interp(q / 100, r, le) for r in c.reshape(-1, c.shape[-1])]).reshape(c.shape[:-1]) for q in qs], -1)


def l1(X, y):
    return QuantileRegressor(quantile=0.5, alpha=0.0, solver='highs').fit(X, y)


def cv(X, y, g):
    o = np.zeros(len(y))
    for tr, va in GroupKFold(5).split(X, y, g):
        o[va] = l1(X[tr], y[tr]).predict(X[va])
    return o


if __name__ == '__main__':
    D = os.path.join(CACHE, 'kaggle_grains'); z = np.load(os.path.join(D, 'grains.npz')); C = pd.read_csv(os.path.join(D, 'crops.csv'), encoding='utf-8')
    P = pct(z['hist'], z['edges'])                      # [crop, filter, weight, (16, 50, 84)] in ln mm
    O = pd.read_csv(os.path.join(CACHE, 'kaggle_cnn', 'oof_14.csv'), encoding='utf-8')
    T = O.groupby('sample').agg(mu=('mu', 'first'), sig=('sig', 'first'), site=('site', 'first'), cnn=('mu_p', 'median'), csig=('sig_p', 'median')); T.index = T.index.astype(str)
    ss, te = C.src == 'ss', C.src == 'test'; best = None
    print(f'SandSnap crops {ss.sum()} / samples {C[ss]["sample"].nunique()} | test crops {te.sum()}')
    for f in (0, 1):
        for w, wn in enumerate(('count', 'area', 'area*minor')):
            S = pd.DataFrame(P[:, f, w], columns=['l16', 'l50', 'l84']).assign(sample=C['sample'].astype(str), src=C.src)
            S['spread'] = (S.l84 - S.l16) / 2
            A = S[S.src == 'ss'].groupby('sample')[['l50', 'spread']].median().join(T, how='inner').dropna()
            y, g = A.mu.values, A.site.values
            o50 = cv(A[['l50']].values, y, g); osg = cv(A[['spread']].values, A.sig.values, g); o2 = cv(A[['l50', 'spread']].values, y, g)
            r = dict(f=f, w=wn, n=len(A), r50=np.corrcoef(A.l50, y)[0, 1], mae50=np.abs(o50 - y).mean(), mae50_const=np.abs(y - np.median(y)).mean(),
                     mae_cnn=np.abs(A.cnn - y).mean(), rsig=np.corrcoef(A.spread, A.sig)[0, 1], mae_sig=np.abs(osg - A.sig).mean(),
                     mae_sig_const=np.abs(A.sig - A.sig.median()).mean(), rsig_cnn=np.corrcoef(A.csig, A.sig)[0, 1], bias=np.median(A.l50 - y))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
            if best is None or r['mae50'] < best[0]['mae50']:
                best = (r, S, A)
    r, S, A = best; print('best for d50:', r['f'], r['w'])
    m50, msg = l1(A[['l50']].values, A.mu.values), l1(A[['spread']].values, A.sig.values)
    print(f'calibration: ln d50 = {m50.intercept_:.3f} + {m50.coef_[0]:.2f} * l50 | sigma = {msg.intercept_:.3f} + {msg.coef_[0]:.2f} * spread')
    G = S[S.src == 'test'].groupby('sample').agg(n=('l50', 'size'), l50=('l50', 'median'), spread=('spread', 'median'), l50_sd=('l50', 'std'))
    G['d50_raw'] = np.exp(G.l50); G['d50_cal'] = np.exp(m50.predict(G[['l50']].values)); G['sig_cal'] = msg.predict(G[['spread']].values)
    G['inside'] = (G.l50 >= A.l50.min()) & (G.l50 <= A.l50.max())
    W = pd.read_csv(os.path.join(CACHE, 'stack_d50_test.csv'), encoding='utf-8').set_index('sample'); G = G.join(np.exp(W[['cnn', 'ws']]))
    G.to_csv(os.path.join(CACHE, 'grains_test.csv'), encoding='utf-8'); pd.set_option('display.width', 220)
    print(G.round(3).to_string()); print('public-sand read for KK 2-3 (diagnostic): d50 0.348, sigma 0.545')
