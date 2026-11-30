"""Diagnostic: are OUR OWN scored A/Bs consistent with the public notebooks' rows being near the truth?
Observed (public mean x 3 = total over the 3 public soils): A - B = -1.28 (sands only), ln02 - B = -10.57 (sands only),
grav - nograv: B(51.96) - final_fines(55.83) = -11.61 (Muenster only). For each hypothesised truth T (a notebook file) and
each pair of public sands, predicted delta = sum over the pair of emd(file1, T) - emd(file2, T)."""
import os, sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, 'src'); sys.path.insert(0, 'research/scripts_2026-11-27')
from common import SUB, COLS, emd
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import nb_compare as C
N = dict(C.N); N['consensus'] = C.med; rd = C.rd; short = C.short
A, B, L, FF = rd('subs/final_fines_native_grav.csv'), rd('subs/final_fines_grav.csv'), rd('subs/final_fines_grav_ln02.csv'), rd('subs/final_fines.csv')
W = {k: rd(f'subs/{k}.csv') for k in ('final_w4_s0.56', 'final_w4_s0.42', 'final_w3_s0.56')}
sands = [s for s in SUB.sample_id if 'Airbus' in s or 'Klein' in s]; mu = 'HPC_Muenster_BS6_9_0-10m'
e = lambda P, T, ids: pd.Series(emd(P.loc[ids].values, T.loc[ids].values), index=ids)
print('Muenster: predicted (grav - nograv) if the notebook row were the truth; observed -11.61')
print('  ' + '  '.join(f'{k.split()[0]} {e(B, T, [mu]).iloc[0] - e(FF, T, [mu]).iloc[0]:+.1f} (our err {e(L, T, [mu]).iloc[0]:.0f})' for k, T in N.items()))
rows = []
for k, T in N.items():
    dAB, dLB = e(A, T, sands) - e(B, T, sands), e(L, T, sands) - e(B, T, sands)
    best = sorted(((abs(dAB[p].sum() + 1.28) + abs(dLB[p].sum() + 10.57), p) for p in map(list, itertools.combinations(sands, 2))), key=lambda x: x[0])[:2]
    for r, p in best:
        rows.append(dict(truth=k, pair=' + '.join(short(s) for s in p), misfit=r, AB=dAB[p].sum(), LB=dLB[p].sum(),
                         ln02_err=e(L, T, p).sum(), nb_best_possible=58.3, **{w.replace('final_', ''): e(P, T, p).sum() for w, P in W.items()}))
pd.set_option('display.width', 250)
print('\nbest-fitting public-sand pairs per hypothesised truth (observed AB -1.28, LB -10.57; errors = total EMD on the pair):')
print(pd.DataFrame(rows).drop(columns='nb_best_possible').round(1).to_string(index=False))
T = N['consensus']; print('\nper sand under truth = consensus:  A-B, ln02-B')
print(pd.DataFrame({'A-B': e(A, T, sands) - e(B, T, sands), 'ln02-B': e(L, T, sands) - e(B, T, sands)}).round(1).rename(index=short).T.to_string())
