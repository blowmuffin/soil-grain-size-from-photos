"""Ledger row 23: can frozen DINOv2 whole-photo features tell a clean sand from a silty one?
Features: cache/kaggle_extdino/feats_dino.pkl (kernel soil-ext-dino; 4.5 and 1.42 px/mm, mean per soil, both scales side by side).
Primary model: standardised features -> ridge on the % finer than 0.063 mm, each train soil held out, ridge strength by
inner cross-validation.  Secondary: mean of the 3 nearest train soils (cosine on standardised features).
Gate: rank correlation >= 0.6 among the train soils with >= 85 % finer than 2 mm, and the clean train sand read < 15 %.
Read-only; nothing here enters a file.   python -P research/scripts_2026-11-29/fines_detector.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import Y
from sandprior import CLEAN, SAND_2MM
F = pd.read_pickle(os.path.join(ROOT, 'cache', 'kaggle_extdino', 'feats_dino.pkl')); fc = [c for c in F.columns if c[0] == 'f' and c[1:].isdigit()]
S = F[F.split != 'ext'].groupby(['split', 'sample', 'px'])[fc].mean().unstack('px'); S.columns = [f'{a}_{b}' for a, b in S.columns]
tr, te = S.loc['train'], S.loc['test']; y = Y.loc[tr.index, '0.063'].astype(float); mk = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(1, 5, 9)))
Z = StandardScaler().fit(tr.values); zt, ze = Z.transform(tr.values), Z.transform(te.values); unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
sim_tt = unit(zt) @ unit(zt).T; np.fill_diagonal(sim_tt, -9)
loo = pd.Series({s: float(mk().fit(tr.drop(s).values, y.drop(s).values).predict(tr.loc[[s]].values)[0]) for s in tr.index}).clip(0, 100)
knn = pd.Series({s: float(y.iloc[np.argsort(-sim_tt[i])[:3]].mean()) for i, s in enumerate(tr.index)})
sandy = list(Y.index[(Y['2'] >= SAND_2MM) & Y.index.isin(tr.index)]); clean = list(CLEAN.index)
r_all, r_s = spearmanr(loo, y)[0], spearmanr(loo[sandy], y[sandy])[0]; k_all, k_s = spearmanr(knn, y)[0], spearmanr(knn[sandy], y[sandy])[0]
print(f'{len(tr)} train soils, {len(sandy)} with >= {SAND_2MM:g} % finer than 2 mm, clean: {clean}')
print(f'ridge, held out: rank correlation all {r_all:+.2f}, sandy {r_s:+.2f}, mean abs error all {np.abs(loo - y).mean():.1f}, sandy {np.abs(loo[sandy] - y[sandy]).mean():.1f} | 3 nearest: all {k_all:+.2f}, sandy {k_s:+.2f}')
pd.set_option('display.width', 200); print(pd.DataFrame({'fines label': y[sandy], 'ridge held out': loo[sandy], '3 nearest': knn[sandy], '% < 2 mm': Y.loc[sandy, '2']}).sort_values('fines label').round(1).to_string())
ok = r_s >= 0.6 and all(loo[c] < 15 for c in clean); print('GATE', 'PASS' if ok else 'FAIL', f'(sandy rank correlation {r_s:+.2f}, needs 0.60; clean train sand read {[round(loo[c], 1) for c in clean]}, needs below 15)')
M = mk().fit(tr.values, y.values); RT = pd.read_csv(os.path.join(ROOT, 'cache', 'route_test.csv'), encoding='utf-8').set_index('sample'); sim = unit(ze) @ unit(zt).T
T = pd.DataFrame({'routed sand': RT.loc[te.index, 'sand'], 'ridge fines %': np.clip(M.predict(te.values), 0, 100), '3 nearest fines %': [float(y.iloc[np.argsort(-r)[:3]].mean()) for r in sim],
                  'nearest train soils (fines %)': [', '.join(f'{tr.index[j]} ({y.iloc[j]:.0f})' for j in np.argsort(-r)[:3]) for r in sim]}, index=te.index)
print('--- test soils (for information unless the gate passed)'); print(T.round(1).to_string())
