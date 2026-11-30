"""Regret table for the pair of finals (LOOP.md step 5). Scenarios = the truth looks like one of the 8 code-built
files {family: CNN | DINO} x {sorting: 0.56 | 0.46} x {Lidl: no cover line | half cover line}. For a pair of files the
loss in a scenario is the smaller of the two files' summed EMD to the scenario file over the 7 private soils, divided
by 7 (= private score points lost if that scenario were exactly true). Diagnostic; chooses nothing by itself.
python -P research/scripts_2026-11-27/regret.py -> cache/regret.csv
"""
import itertools, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src'); sys.path.insert(0, 'research')
from common import emd
from scorecard import rd, PUB
name = lambda d, s, g: f"final_w4_s{s}_{d}_c0.2,0.63_top{'_g2w0' if g == '0' else ''}_s20sam_c63_grfine"
SC = {(d, s, g): rd(name(d, s, g)) for d in ('ens', 'dino') for s in ('0.56', '0.46') for g in ('0', '0.5')}
CA = {(d, s, g): rd(name(d, s, g)) for d in ('ens', 'dino', 'ens2') for s in ('0.56', '0.51', '0.46') for g in ('0', '0.5')}
priv = [i for i in next(iter(SC.values())).index if i not in PUB]
L = pd.DataFrame({c: {s: emd(SC[s].loc[priv].values, CA[c].loc[priv].values).sum() / 7 for s in SC} for c in CA})   # rows scenarios, cols candidate files
rows = []
for a, b in itertools.combinations(CA, 2):
    m = np.minimum(L[a], L[b]); rows.append(dict(a='/'.join(a), b='/'.join(b), worst=m.max(), mean=m.mean(), worst_if_g0=m[[s for s in SC if s[2] == '0']].max(), mean_if_g0=m[[s for s in SC if s[2] == '0']].mean()))
R = pd.DataFrame(rows); R.to_csv('cache/regret.csv', index=False); pd.set_option('display.width', 200)
print('single files, worst / mean loss over the 8 scenarios (private points):'); S = pd.DataFrame({'worst': L.max(), 'mean': L.mean()}); S.index = ['/'.join(i) for i in S.index]; print(S.sort_values('mean').head(5).round(2).to_string())
print('best pairs by worst case:'); print(R.sort_values(['worst', 'mean']).head(5).round(2).to_string(index=False))
print('best pairs by mean:'); print(R.sort_values(['mean', 'worst']).head(4).round(2).to_string(index=False))
cur = R[(R.a == 'ens/0.56/0') & (R.b == 'dino/0.56/0') | (R.b == 'ens/0.56/0') & (R.a == 'dino/0.56/0')]; print('current pair v9:'); print(cur.round(2).to_string(index=False))
