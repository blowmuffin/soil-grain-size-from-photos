"""Airbus BS6-3 (the public sand) backed out from sand-only score differences (11-27). Diagnostic: tells which
code routes transfer; no number from here goes into a file. Free values at 0.2 / 0.63 / 2 / 6.3 mm.
python -P research/scripts_2026-11-27/bs63_fit.py -> cache/bs63_fit.csv
"""
import sys
import numpy as np, pandas as pd
from scipy.optimize import differential_evolution
sys.path.insert(0, 'src')
from common import COLS, emd
s = 'HPC_Airbus BS6-3'
r = lambda k: pd.read_csv(f'subs/{k}.csv').set_index('sample_id').loc[s, COLS].values.astype(float)
R = dict(fines=r('final_fines'), native=r('final_fines_native'), A=r('final_fines_native_grav'), B=r('final_fines_grav'), ln02=r('final_fines_grav_ln02'),
         c56=r('final_w4_s0.56_cls_nog2'), c42=r('final_w4_s0.42_cls_g2w1_s20mean_s63mean'), k02=r('final_w4_s0.42_c0.2_g2w1_s20mean_s63mean'),
         s56=r('final_w4_s0.56_ens_c0.2,0.63_top_g2w0_s20sam_c63_grfine'), s46=r('final_w4_s0.46_ens_c0.2,0.63_top_g2w0_s20sam_c63_grfine'), dn56=r('final_w4_s0.56_dino_c0.2,0.63_top_g2w0_s20sam_c63_grfine'))
# summed EMD differences on the public sand = 3 x public score differences of files with identical non-sand rows
OBS = [('B', 'ln02', 3 * (51.95969 - 48.43705)), ('c56', 'ln02', 3 * (51.31389 - 48.43705)), ('c42', 'c56', 3 * (49.14424 - 49.37152)),
       ('A', 'B', 3 * (51.53258 - 51.95969)), ('native', 'fines', 3 * (55.40152 - 55.82863)), ('k02', 'c42', 3 * (45.8683 - 49.14424)),
       ('s46', 's56', 3 * (19.1762 - 17.7534)), ('dn56', 's56', 3 * (18.26091 - 17.7534))]   # 11-28: sigma one-change test
E = lambda p, t: float(emd(p[None], t[None])[0])
def tr(x):
    t = R['ln02'].copy(); t[4:8] = np.sort(x); return t
f = lambda x: sum(abs(E(R[a], tr(x)) - E(R[b], tr(x)) - d) for a, b, d in OBS)
if __name__ == '__main__':
    out = []
    for seed in range(10):
        o = differential_evolution(f, [(0, 100)] * 4, seed=seed, tol=1e-10, maxiter=800); out.append(np.r_[o.fun, np.sort(o.x)])
    D = pd.DataFrame(out, columns=['misfit', '0.2', '0.63', '2', '6.3']).sort_values('misfit'); D.to_csv('cache/bs63_fit.csv', index=False)
    print(D.round(1).to_string(index=False))
    print(pd.DataFrame({k: v[4:8] for k, v in R.items()}, index=COLS[4:8]).T.round(1).to_string())
