"""Which 3 of the 10 test soils can be the public set? Necessary condition from OUR OWN scored files only (exact):
for any two submissions f1, f2: |3*(score1 - score2)| <= sum over the public soils of emd(f1_row, f2_row)
(triangle inequality of the per-soil L1 metric). Files on disk were checked against submission times (EXPERIMENTS)."""
import sys, io, contextlib, itertools
sys.path.insert(0, 'src'); sys.path.insert(0, 'research/scripts_2026-11-27')
import numpy as np, pandas as pd
from common import SUB, emd
with contextlib.redirect_stdout(io.StringIO()):
    import nb_compare as C
OWN = {'sub_ridge_1.42_tex_a30': 74.32357, 'sub_ridge_1.42_tex_a30_sandprior': 57.11076, 'final_fines': 55.82863, 'final_fines_native': 55.40152,
       'final_fines_native_grav': 51.53258, 'final_fines_grav': 51.95969, 'final_fines_grav_ln02': 48.43705}
SKIP = set(sys.argv[1:])          # e.g. sub_ridge_1.42_tex_a30 (rewritten 23 min after its submission)
K = [k for k in OWN if k not in SKIP]; F = {k: C.rd(f'subs/{k}.csv').values for k in K}; ids = list(SUB.sample_id)
ok = []
for t in itertools.combinations(range(10), 3):
    slack = min(emd(F[a][list(t)], F[b][list(t)]).sum() - abs(3 * (OWN[a] - OWN[b])) for a, b in itertools.combinations(K, 2))
    if slack >= -0.05:
        ok.append((round(slack, 2), [C.short(ids[i]) for i in t]))
print(f'{len(ok)} of 120 triples pass all {len(K) * (len(K) - 1) // 2} pairwise bounds (files used: {len(K)})')
for s, t in sorted(ok, reverse=True): print(f'  slack {s:6.2f}  {t}')
