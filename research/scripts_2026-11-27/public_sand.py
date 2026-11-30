"""Exact read of the single public sand from OUR OWN scored A/Bs (public = 2 gravel soils + KK 2-3, see public_triples.py).
Sand-only pairs (the other rows are identical in both files, so they cancel):
  base -> sandprior  gain 51.64 (columns <= 0.2 mm) ; B -> ln02 gain 10.57 (0.2 mm only) ; A vs B: A better by 1.28 (0.2/0.63/2 mm).
Then compares every code route's d50 with the implied one. Diagnostic: a transfer check, no number is copied into a file."""
import sys, io, contextlib
from statistics import NormalDist
sys.path.insert(0, 'src'); sys.path.insert(0, 'research/scripts_2026-11-27')
import numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import nb_compare as C
rd = lambda k: C.rd(f'subs/{k}.csv'); k = 'HPC_Kleinkummerfeld 2-3'; N = NormalDist()
base, prior, A, B, L = [rd(n).loc[k] for n in ['sub_ridge_1.42_tex_a30', 'sub_ridge_1.42_tex_a30_sandprior', 'final_fines_native_grav', 'final_fines_grav', 'final_fines_grav_ln02']]
g_ln = 3 * (51.95969 - 48.43705); t02 = (B['0.2'] + L['0.2'] - 2 * g_ln) / 2
g_ab = 3 * (51.95969 - 51.53258)            # A better than B by this much (EMD); interior columns weigh 0.5
a02 = abs(B['0.2'] - t02) - abs(A['0.2'] - t02)                      # points by which A is better at 0.2
lo_hi = []
for s2 in (+1, -1):                                                   # truth at 2 mm above B's value / below A's value
    d = a02 + s2 * (-(B['2'] - A['2'])) - 2 * g_ab                    # points by which B must be better at 0.63
    lo_hi.append((A['0.63'] + B['0.63'] + d) / 2)
short = 3 * (74.32357 - 57.11076); full = float(C.emd(base.values, prior.values)[0])
w = np.array([0.25, 0.5, 0.5, 0.5]); p = prior[['0.002', '0.0063', '0.02', '0.063']].values
kf = 1 + (full - short) / (2 * (w * p).sum())
print(f'0.2 mm: {t02:.1f} | 0.63 mm: {min(lo_hi):.1f} .. {max(lo_hi):.1f} | fines gain {short:.2f} of max {full:.2f} -> fines about {p[-1] * kf:.1f} % if scaled evenly')
f = p[-1] * kf; t63 = np.mean(lo_hi); z1, z2 = N.inv_cdf((t02 - f) / (99 - f)), N.inv_cdf((t63 - f) / (99 - f))
sg = np.log(0.63 / 0.2) / (z2 - z1); d50 = float(np.exp(np.log(0.63) - z2 * sg)); print(f'lognormal through both points: d50 {d50:.3f} mm, sigma {sg:.3f}')
T = pd.read_csv('cache/stack_d50_test.csv').set_index('sample'); r = np.exp(T.loc[k, ['cnn', 'ws', 'ivm', 'stk']])
print('routes for this sand (d50 mm):', r.round(3).to_dict(), '| ln(route / implied):', np.log(r / d50).round(2).to_dict())
for nm, mu, s in (('ws + 0.56', T.loc[k, 'ws'], 0.56), ('stack + 0.56 (W4)', T.loc[k, 'stk'], 0.56), ('cnn + 0.42', T.loc[k, 'cnn'], 0.42)):
    F = lambda d: 2.78 + 97.22 * N.cdf((np.log(d) - mu) / s)
    print(f'  {nm:18s} 0.2 / 0.63 = {F(0.2):5.1f} / {F(0.63):5.1f}   error vs read {0.5 * (abs(F(0.2) - t02) + abs(F(0.63) - t63)):5.1f} EMD')
print(f'  ln02 (scored)      0.2 / 0.63 = {L["0.2"]:5.1f} / {L["0.63"]:5.1f}   error vs read {0.5 * (abs(L["0.2"] - t02) + abs(L["0.63"] - t63)):5.1f} EMD')
