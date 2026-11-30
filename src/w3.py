"""W3 per-sand final (PLAN.md): base = subs/final_fines_grav_ln02.csv (B + lognormal 0.2, public 48.44, best so far).
On the 7 sands only, 0.2 and 0.63 mm come from one lognormal sand curve per soil:
  ln d50 = inverse-variance mean of CNN v1 @14 px/mm (SandSnap CV MAE ln 0.135) and calibrated native watershed E
           (CV MAE ln 0.197); sigma = 0.56 (H616, the only clean train sand) unless SOIL_W3_SIGMA is set;
  F(d) = f + (100 - f) * Phi((ln d - ln d50) / sigma), f = the fines rule's % < 0.063 mm (unchanged).
Everything else (fines, 2 mm and coarser, non-sands) is kept from the base file. Nothing is fitted on the public sands.

python -P src/w3.py  -> subs/final_w3_s<sigma>.csv + per-sand table and EMD moves vs A / B / ln02
"""
import os, sys
import numpy as np
import pandas as pd
from math import erf, sqrt
Phi = np.vectorize(lambda z: 0.5 * (1 + erf(z / sqrt(2))))
sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE, SUBS, COLS, emd, fix, check_submission  # noqa: E402

SIGMA = float(os.environ.get('SOIL_W3_SIGMA', 0.56))
MAE_CNN, MAE_WS = 0.135, 0.197


def rd(name):
    return pd.read_csv(os.path.join(SUBS, f'{name}.csv'), encoding='utf-8').set_index('sample_id')


def d50_table(sands):
    cnn = pd.read_csv(os.path.join(CACHE, 'kaggle_cnn', 'comp_pred.csv'), encoding='utf-8')  # own Kaggle output
    cnn = cnn[(cnn.split == 'test') & (cnn.R == 14.0)].groupby('sample').mu_p.median()
    ws = np.log(pd.read_csv(os.path.join(CACHE, 'calib_native_test.csv'), encoding='utf-8').set_index('sample')['d50|E'])
    w1, w2 = MAE_CNN ** -2, MAE_WS ** -2
    T = pd.DataFrame({'cnn': np.exp(cnn.reindex(sands)), 'ws': np.exp(ws.reindex(sands))})
    T['mu'] = (w1 * np.log(T.cnn) + w2 * np.log(T.ws)) / (w1 + w2)
    T['d50'] = np.exp(T.mu)
    return T


if __name__ == '__main__':
    L, A, B = rd('final_fines_grav_ln02'), rd('final_fines_native_grav'), rd('final_fines_grav')
    sands = [s for s in L.index if 'Airbus' in s or 'Kleinkummer' in s]
    T = d50_table(sands); assert T.notna().all().all(), T
    P = L.copy(); f = P.loc[sands, '0.063']
    for c in ('0.2', '0.63'):
        P.loc[sands, c] = f + (100 - f) * Phi((np.log(float(c)) - T.mu) / SIGMA)
    P[COLS] = fix(P[COLS].values)
    out = P.reset_index().round(4); out[COLS] = fix(out[COLS].values); check_submission(out)
    path = os.path.join(SUBS, f'final_w3_s{SIGMA:g}.csv'); out.to_csv(path, index=False, encoding='utf-8')
    P = out.set_index('sample_id')
    T['F02'] = P.loc[sands, '0.2']; T['F063'] = P.loc[sands, '0.63']
    T['F063_A'], T['F063_B'], T['F02_ln02'] = A.loc[sands, '0.63'], B.loc[sands, '0.63'], L.loc[sands, '0.2']
    for n, R in (('A', A), ('B', B), ('ln02', L)):
        T[f'emd_vs_{n}'] = emd(R.loc[sands, COLS].values, P.loc[sands, COLS].values)
    pd.set_option('display.width', 220)
    print('wrote', path, '| sigma', SIGMA); print(T.drop(columns='mu').round(2).to_string())
