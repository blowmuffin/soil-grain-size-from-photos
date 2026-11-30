"""Stacked ln d50 of sands: how should the CNN (SandSnap, out-of-fold) and the calibrated native watershed be combined?
Truth = SandSnap sieve ln d50 per sample. Everything is grouped by SandSnap site (GroupKFold), nothing from the
competition test set is fitted. Compares: CNN raw, CNN recalibrated (linear, undoes its shrinkage to the middle),
watershed (median regression on E), inverse-variance mean (src/w3.py), and a stacked linear model (L1).

python -P src/stack_d50.py  -> cache/stack_d50_test.csv + printed CV table and the disagreement check
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE  # noqa: E402
from calib_native import test_readings  # noqa: E402


def l1(X, y):
    return QuantileRegressor(quantile=0.5, alpha=0.0, solver='highs').fit(X, y)


def cv_pred(X, y, groups, k=5):
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(k).split(X, y, groups):
        oof[va] = l1(X[tr], y[tr]).predict(X[va])
    return oof


if __name__ == '__main__':
    O = pd.read_csv(os.path.join(CACHE, 'kaggle_cnn', 'oof_14.csv'), encoding='utf-8')          # own Kaggle output
    cnn = O.groupby('sample').agg(cnn=('mu_p', 'median'), csig=('sig_p', 'median'), mu=('mu', 'first'), sig=('sig', 'first'), site=('site', 'first'))
    N = pd.read_csv(os.path.join(CACHE, 'kaggle_native', 'native_summary.csv'), encoding='utf-8').dropna(subset=['E'])
    N['sample'] = N['sample'].astype(cnn.index.dtype); D = cnn.join(N.set_index('sample')[['E', 'st_14', 'ub_14']], how='inner').dropna()
    y, g = D.mu.values, D.site.values
    print(f'samples with both routes: {len(D)}  sites: {D.site.nunique()}  constant MAE {np.abs(y - np.median(y)).mean():.3f}')
    D['ws'] = cv_pred(D[['E']].values, y, g)                      # calibrated watershed, out-of-fold
    D['cnn_cal'] = cv_pred(D[['cnn']].values, y, g)
    w1, w2 = 0.135 ** -2, 0.197 ** -2; D['ivm'] = (w1 * D.cnn + w2 * D.ws) / (w1 + w2)
    D['stk'] = cv_pred(D[['cnn', 'ws']].values, y, g)
    for c in ('cnn', 'cnn_cal', 'ws', 'ivm', 'stk'):
        e = D[c] - y; print(f'  {c:8s} MAE {np.abs(e).mean():.3f}  bias {e.mean():+.3f}  r {np.corrcoef(D[c], y)[0, 1]:.2f}')
    m_cal, m_st = l1(D[['cnn']].values, y), l1(D[['cnn', 'ws']].values, y)
    print(f'cnn_cal: mu = {m_cal.intercept_:.3f} + {m_cal.coef_[0]:.2f} * cnn | stack: {m_st.intercept_:.3f} + {m_st.coef_[0]:.2f} * cnn + {m_st.coef_[1]:.2f} * ws')
    dis = D.cnn - D.ws
    for lo, hi in ((-9, -0.2), (-0.2, 0.2), (0.2, 0.4), (0.4, 9)):
        s = D[(dis > lo) & (dis <= hi)]
        if len(s):
            print(f'  cnn - ws in ({lo}, {hi}]: n={len(s):3d}  |err| cnn {np.abs(s.cnn - s.mu).mean():.3f}  cnn_cal {np.abs(s.cnn_cal - s.mu).mean():.3f}  ws {np.abs(s.ws - s.mu).mean():.3f}  ivm {np.abs(s.ivm - s.mu).mean():.3f}  stack {np.abs(s.stk - s.mu).mean():.3f}  mean(truth - cnn) {(s.mu - s.cnn).mean():+.3f}')
    for lo, hi in ((-9, np.log(0.25)), (np.log(0.25), np.log(0.4)), (np.log(0.4), 9)):   # by CNN reading: is the coarse end trustworthy?
        s = D[(D.cnn > lo) & (D.cnn <= hi)]
        print(f'  cnn d50 in ({np.exp(lo):.2f}, {np.exp(hi):.2f}]: n={len(s):3d}  true d50 median {np.exp(s.mu.median()):.2f}  mean(truth - cnn) {(s.mu - s.cnn).mean():+.3f}  true sigma median {s.sig.median():.2f}')
    # test sands
    C = pd.read_csv(os.path.join(CACHE, 'kaggle_cnn', 'comp_pred.csv'), encoding='utf-8')
    C = C[(C.split == 'test') & (C.R == 14.0)].groupby('sample').agg(cnn=('mu_p', 'median'), csig=('sig_p', 'median'))
    te = test_readings(); RT = pd.read_csv(os.path.join(CACHE, 'route_test.csv'), encoding='utf-8').set_index('sample')   # router decision from final.py
    sand = pd.Index([s for s in RT.index[RT.sand == 1]]); assert set(sand) <= set(te.index) and set(sand) <= set(C.index), 'a routed sand has no native reading / CNN prediction'
    T = C.loc[sand].copy(); T['ws'] = l1(D[['E']].values, y).predict(te.loc[sand, ['E']].values)
    T['cnn_cal'] = m_cal.predict(T[['cnn']].values); T['ivm'] = (w1 * T.cnn + w2 * T.ws) / (w1 + w2); T['stk'] = m_st.predict(T[['cnn', 'ws']].values)
    T.to_csv(os.path.join(CACHE, 'stack_d50_test.csv'), encoding='utf-8')
    print(np.exp(T[['cnn', 'cnn_cal', 'ws', 'ivm', 'stk']]).round(3).join(T.csig.round(2)).to_string())
