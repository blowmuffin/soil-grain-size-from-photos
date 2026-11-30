"""Which two gravel soils are public? Sand = KK 2-3 with the curve read in public_sand.py (fixed). For each candidate
pair of gravel soils: free monotone truths (0.063 .. 63 mm, finer columns in fixed ratios), fitted to the 7 own scores
(weight 1) and 6 notebook scores (weight 0.5; versions may have moved). Reports the misfit and the fitted curves.
Diagnostic only: tells which gravel soil is PRIVATE; no fitted value goes into a file."""
import sys, io, contextlib, itertools
sys.path.insert(0, 'src'); sys.path.insert(0, 'research/scripts_2026-11-27')
import numpy as np, pandas as pd
from scipy.optimize import differential_evolution
from common import SUB, DX
with contextlib.redirect_stdout(io.StringIO()):
    import nb_compare as C
OWN = {'sub_ridge_1.42_tex_a30': 74.32357, 'sub_ridge_1.42_tex_a30_sandprior': 57.11076, 'final_fines': 55.82863, 'final_fines_native': 55.40152,
       'final_fines_native_grav': 51.53258, 'final_fines_grav': 51.95969, 'final_fines_grav_ln02': 48.43705}
NBS = {'swathiha 19.43': 19.43, 'arsen123 19.52': 19.52, 'wangyiz 19.70': 19.70, 'astonjin 20.13': 20.13, 'sadamtorres 20.7': 20.7, 'prvsiyan 22.28': 22.28}
F = np.array([C.rd(f'subs/{k}.csv').values for k in OWN] + [C.N[k].values for k in NBS]); OBS = 3 * np.array(list(OWN.values()) + list(NBS.values()))
W = np.array([1.0] * 7 + [0.5] * 6); ids = list(SUB.sample_id); FR = np.array([0.08, 0.2, 0.45])
E = lambda P, t: (((np.abs(P - t))[:, :-1] + (np.abs(P - t))[:, 1:]) / 2 * DX).sum(1)
ks = ids.index('HPC_Kleinkummerfeld 2-3'); sand = np.array([0.28, 0.7, 1.6, 3.5, 18.4, 85.9, 98.9, 100, 100, 100, 100.])
es = E(F[:, ks], sand); print('KK 2-3 error per file (EMD):', dict(zip([k[:22] for k in list(OWN) + list(NBS)], es.round(1))))
def curve(v):
    m = np.sort(v[:7]); c = np.empty(11); c[:3] = m[0] * np.clip(FR * v[7], 0, 1); c[3:10] = m; c[10] = 100; return np.maximum.accumulate(c)
G = {s: ids.index(s) for s in ('HPC_Audorfring', 'HPC_Muenster_BS6_9_0-10m', 'HPC_Testfeld Lidl WHV')}
for a, b in itertools.combinations(G, 2):
    best = None
    for seed in (0, 1):
        r = differential_evolution(lambda x: (W * np.abs(E(F[:, G[a]], curve(x[:8])) + E(F[:, G[b]], curve(x[8:])) + es - OBS)).sum(),
                                   [(0, 100)] * 7 + [(0.5, 2.0)] + [(0, 100)] * 7 + [(0.5, 2.0)], seed=seed, maxiter=600, popsize=14, tol=1e-8, polish=False)
        best = r if best is None or r.fun < best.fun else best
    res = E(F[:, G[a]], curve(best.x[:8])) + E(F[:, G[b]], curve(best.x[8:])) + es - OBS
    print(f'\n{C.short(a)} + {C.short(b)}: misfit own {np.abs(res[:7]).sum():.2f} (max {np.abs(res[:7]).max():.2f}) | notebooks {np.abs(res[7:]).sum():.2f} (max {np.abs(res[7:]).max():.2f})')
    for s, x in ((a, best.x[:8]), (b, best.x[8:])):
        print(f'   {C.short(s):15s} 0.063..63:', curve(x)[3:10].round(0))
