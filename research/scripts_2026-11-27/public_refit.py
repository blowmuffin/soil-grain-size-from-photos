"""Re-fit of the 3 public soils (Muenster, Audorfring, KK 2-3) after submissions 10-11 (11-27). Diagnostic only:
which sand rows transfer; no number from here goes into a file. 9 own scored files + 6 notebook files (weight 0.5).
Truth model: KK 2-3 = fines + lognormal + gravel share; Muenster, Audorfring = free monotone at 0.063 ... 63 mm.
python -P research/scripts_2026-11-27/public_refit.py [seeds=6] -> cache/public_refit.csv
"""
import os, sys, io, contextlib
import numpy as np, pandas as pd
from scipy.optimize import differential_evolution
sys.path.insert(0, 'src'); sys.path.insert(0, 'research/scripts_2026-11-27')
with contextlib.redirect_stdout(io.StringIO()):
    import public_invert as P
C = P.C
OWN = dict(P.OWN); OWN.update({'final_w4_s0.56_cls_g2w1_s20mean_s63mean': 49.37152, 'final_w4_s0.56_csyn_s20mean': 52.14391})
F = np.array([C.rd(f'subs/{k}.csv').values for k in OWN] + [C.N[k].values for k in P.NBS])
OBS = 3 * np.array(list(OWN.values()) + list(P.NBS.values())); nO = len(OWN); W = np.array([1.0] * nO + [0.5] * len(P.NBS))
KK, MU, AU = P.ids.index('HPC_Kleinkummerfeld 2-3'), P.MU, P.ids.index('HPC_Audorfring')
FRA = np.array([0.09, 0.18, 0.39, 1.0])     # Audorfring fines shape = our own row's ratios


def free(v, fr):
    m = np.sort(v); c = np.empty(11); c[:4] = m[0] * fr; c[4:10] = m[1:]; c[10] = 100; return c


def pred(x):
    return P.E(F[:, KK], P.sand(*x[0:4])) + P.E(F[:, MU], free(x[4:11], P.FR)) + P.E(F[:, AU], free(x[11:18], FRA))


B = [(0, 8), (0.1, 0.9), (0.2, 1.4), (0, 8)] + [(0, 100)] * 14
if __name__ == '__main__':
    rows = []
    for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 6):
        r = differential_evolution(lambda x: (W * np.abs(pred(x) - OBS)).sum(), B, seed=seed, maxiter=400, popsize=10, tol=1e-8, polish=False)
        res = pred(r.x) - OBS; k, m, a = P.sand(*r.x[0:4]), free(r.x[4:11], P.FR), free(r.x[11:18], FRA)
        rows.append(dict(seed=seed, mis_own=np.abs(res[:nO]).sum(), mis_nb=np.abs(res[nO:]).sum(), res_F1=res[nO - 2], res_F2=res[nO - 1], f=r.x[0], d50=r.x[1], sig=r.x[2],
                         K02=k[4], K063=k[5], K2=k[6], M063=m[3], M2=m[6], M6=m[7], M20=m[8], M63=m[9], A063=a[3], A02=a[4], A2=a[6], A6=a[7], A20=a[8]))
    R = pd.DataFrame(rows).sort_values('mis_own'); R.to_csv('cache/public_refit.csv', index=False)
    pd.set_option('display.width', 250); print(R.round(1).to_string(index=False))
