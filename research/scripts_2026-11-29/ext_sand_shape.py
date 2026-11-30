"""Ledger row 18: what do the sieve curves of 315 lab soils (Montreal Photogranulometry, labels only) say about the
sorting of the sand fraction, in the form the finals use it?
The finals write F(d) = f + (P2 - f) * Phi((ln d - ln d50) / sigma) at 0.2 and 0.63 mm, with sigma = 0.56 for every sand.
Here, for each soil: f = % finer than 0.08 mm, P2 = % finer than 2 mm, G(d) = (F(d) - f) / (P2 - f) at the measured
sieves 0.16, 0.315, 0.63, 1.25 mm; a least-squares line probit(G) on ln d gives the median size and the sorting; the
"two-point" sorting uses the grid values at 0.2 and 0.63 mm only (the two columns the metric sees).
Clean sand (as fixed in the ledger): at most 5 % finer than 0.08 mm and at least 90 % finer than 2 mm.
Read-only.   python -P research/scripts_2026-11-29/ext_sand_shape.py   -> cache/ext_sand_shape.csv
"""
import os
import numpy as np, pandas as pd
from scipy.stats import norm
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S = pd.read_csv(os.path.join(ROOT, 'external', 'photogranulometry', 'samples.csv'), dtype={'sample_id': str})
SV = [0.16, 0.315, 0.63, 1.25]; rows = []
for r in S.to_dict('records'):
    f, p2 = r['%_0.08mm'], r['%_2mm']
    if not (np.isfinite(f) and np.isfinite(p2)) or p2 - f < 20:
        continue
    g = np.array([(r[f'%_{d}mm'] - f) / (p2 - f) for d in SV]); ok = np.isfinite(g) & (g > 0.02) & (g < 0.98)
    o = dict(sample=r['sample_id'], type=r['type'], fines=f, p2=p2, n_pts=int(ok.sum()))
    if ok.sum() >= 2:
        b, a = np.polyfit(np.log(np.array(SV)[ok]), norm.ppf(g[ok]), 1); o['sig_ls'] = 1 / b; o['d50_ls'] = float(np.exp(-a / b))
    g2, g6 = (r['grid_0.2mm'] - f) / (p2 - f), (r['grid_0.63mm'] - f) / (p2 - f)
    if np.isfinite(g2) and np.isfinite(g6) and 0.01 < g2 < g6 < 0.99:
        z2, z6 = norm.ppf(g2), norm.ppf(g6); o['sig_2pt'] = (np.log(0.63) - np.log(0.2)) / (z6 - z2); o['d50_2pt'] = float(np.exp(np.log(0.2) - z2 * o['sig_2pt']))
    rows.append(o)
T = pd.DataFrame(rows); T.to_csv(os.path.join(ROOT, 'cache', 'ext_sand_shape.csv'), index=False); pd.set_option('display.width', 200)
print(f'{len(S)} soils, {len(T)} with a sand fraction of at least 20 %; with fines <= 5 %: {(T.fines <= 5).sum()}; clean sands (fines <= 5 %, 2 mm >= 90 %): {((T.fines <= 5) & (T.p2 >= 90)).sum()}')


def study(name, m):
    d = T[m].dropna(subset=['sig_2pt', 'd50_2pt']); n = len(d)
    if n < 5:
        print(f'{name}: only {n} soils'); return
    x, y = np.log(d.d50_2pt.values), d.sig_2pt.values; b, a = np.polyfit(x, y, 1)
    e_lin, e_con = np.zeros(n), np.zeros(n)
    for i in range(n):
        k = np.arange(n) != i; bb, aa = np.polyfit(x[k], y[k], 1); e_lin[i] = abs(bb * x[i] + aa - y[i]); e_con[i] = abs(np.median(y[k]) - y[i])
    print(f'{name}: n {n} | median size {np.exp(np.median(x)):.2f} mm (10-90 %: {np.exp(np.percentile(x, 10)):.2f} to {np.exp(np.percentile(x, 90)):.2f}) | two-point sorting: median {np.median(y):.3f}, mean {y.mean():.3f}, 10-90 %: {np.percentile(y, 10):.2f} to {np.percentile(y, 90):.2f}, SD {y.std():.3f}')
    print(f'    sorting = {a:.3f} + {b:.3f} ln(size): r {np.corrcoef(x, y)[0, 1]:+.2f} | leave-one-out error: line {e_lin.mean():.4f}, constant {e_con.mean():.4f} ({100 * (1 - e_lin.mean() / e_con.mean()):+.1f} %) | at 0.21 mm {a + b * np.log(0.21):.3f}, at 0.34 mm {a + b * np.log(0.34):.3f}, at 0.50 mm {a + b * np.log(0.5):.3f}, at 0.60 mm {a + b * np.log(0.6):.3f}')
    dd = T[m].dropna(subset=['sig_ls']); print(f'    least-squares sorting over four sieves: median {dd.sig_ls.median():.3f} (n {len(dd)}); error of the constant 0.56 against the two-point sorting: {np.abs(0.56 - y).mean():.4f}; of the group median: {np.abs(np.median(y) - y).mean():.4f}')


study('clean sands (fines <= 5 %, 2 mm >= 90 %)', (T.fines <= 5) & (T.p2 >= 90))
study('fines <= 5 %, any gravel content', T.fines <= 5)
study('fines <= 12 %, 2 mm >= 80 %', (T.fines <= 12) & (T.p2 >= 80))
study('all soils with 2 mm >= 80 %', T.p2 >= 80)
c = T[(T.fines <= 5) & (T.p2 >= 90)].dropna(subset=['sig_2pt']).sort_values('d50_2pt')
print('the clean sands:'); print(c[['sample', 'type', 'fines', 'p2', 'd50_2pt', 'sig_2pt', 'sig_ls']].round(3).to_string(index=False))
