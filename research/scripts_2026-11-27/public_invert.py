"""Step 3 (user OK 11-26): which true curves of the 3 public soils (Muenster + 2 sands) reproduce the known public
scores? Uses only scores that already exist: our 7 distinct submissions and 7 public notebooks' output files
(research/nb_outputs; their scores as recorded in research/RESEARCH_2026-11-25.md — notebook versions may have moved,
so they get half weight and are reported separately). No submission is made. Purpose: a transfer check of our sand
readings on lab photos (which sands, what d50 / sigma), NOT a source of numbers for the finals.

Truth model: sand = fines f + (100 - f - g) * lognormal(d50, sigma) + gravel share g above 2 mm (all < 6.3 mm);
Muenster = free monotone values at 0.063 ... 63 mm. For each of the 21 sand pairs: differential evolution on the
absolute misfit of predicted vs observed totals (3 x public mean).
python -P research/scripts_2026-11-27/public_invert.py  -> cache/public_invert.csv
"""
import os, sys, itertools, io, contextlib
from math import erf, sqrt
import numpy as np, pandas as pd
from scipy.optimize import differential_evolution
sys.path.insert(0, 'src'); sys.path.insert(0, 'research/scripts_2026-11-27')
from common import SUB, COLS, X_MM, DX
with contextlib.redirect_stdout(io.StringIO()):
    import nb_compare as C
OWN = {'sub_ridge_1.42_tex_a30': 74.32357, 'sub_ridge_1.42_tex_a30_sandprior': 57.11076, 'final_fines': 55.82863, 'final_fines_native': 55.40152,
       'final_fines_native_grav': 51.53258, 'final_fines_grav': 51.95969, 'final_fines_grav_ln02': 48.43705}
NBS = {'swathiha 19.43': 19.43, 'arsen123 19.52': 19.52, 'wangyiz 19.70': 19.70, 'astonjin 20.13': 20.13, 'sadamtorres 20.7': 20.7, 'prvsiyan 22.28': 22.28}
F = [C.rd(f'subs/{k}.csv').values for k in OWN] + [C.N[k].values for k in NBS]
F = np.array(F); OBS = 3 * np.array(list(OWN.values()) + list(NBS.values())); W = np.array([1.0] * len(OWN) + [0.5] * len(NBS)); nO = len(OWN)
ids = list(SUB.sample_id); sands = [i for i, s in enumerate(ids) if 'Airbus' in s or 'Klein' in s]; MU = ids.index('HPC_Muenster_BS6_9_0-10m')
Phi = np.vectorize(lambda z: 0.5 * (1 + erf(z / sqrt(2)))); LX = np.log(X_MM)
FR = np.array([0.08, 0.2, 0.45, 1.0])       # share of the 0.063 mm value at 0.002 / 0.0063 / 0.02 / 0.063 (clean sand, H616-like)


def sand(f, d50, sg, g):
    c = f + (100 - f - g) * Phi((LX - np.log(d50)) / sg); c[:4] = f * FR; c[7:] = 100; c[6] = min(c[6], 100 - g); return np.maximum.accumulate(c)


def muen(v):
    m = np.sort(v) ; c = np.empty(11); c[:4] = m[0] * FR; c[4:10] = m[1:]; c[3] = m[0]; c[10] = 100; return c


def E(P, t):
    e = np.abs(P - t); return ((e[:, :-1] + e[:, 1:]) / 2 * DX).sum(1)


def pred(x, i, j):
    return E(F[:, i], sand(*x[0:4])) + E(F[:, j], sand(*x[4:8])) + E(F[:, MU], muen(x[8:15]))


B = [(0, 8), (0.1, 0.9), (0.2, 1.4), (0, 8)] * 2 + [(0, 100)] * 7
rows = []
for i, j in itertools.combinations(sands, 2):
    r = differential_evolution(lambda x: (W * np.abs(pred(x, i, j) - OBS)).sum(), B, seed=0, maxiter=250, popsize=12, tol=1e-7, polish=False)
    res = pred(r.x, i, j) - OBS; a, b = sand(*r.x[0:4]), sand(*r.x[4:8])
    rows.append(dict(s1=C.short(ids[i]), s2=C.short(ids[j]), mis_own=np.abs(res[:nO]).sum(), mis_nb=np.abs(res[nO:]).sum(),
                     d50_1=r.x[1], sig_1=r.x[2], F02_1=a[4], F063_1=a[5], d50_2=r.x[5], sig_2=r.x[6], F02_2=b[4], F063_2=b[5],
                     M2=muen(r.x[8:15])[6], M20=muen(r.x[8:15])[8], M63=muen(r.x[8:15])[9]))
R = pd.DataFrame(rows).sort_values('mis_own'); R.to_csv('cache/public_invert.csv', index=False)
pd.set_option('display.width', 250); print(R.round(2).to_string(index=False))
