"""How much of each scored file's public score sits on the two public non-sands, now that BS6-3 is pinned (11-28).
Diagnostic only (uses public scores and the public notebooks' files): nothing here may enter a submission file.
summed EMD on Audorfring + Muenster = 3 x public score - EMD(file's BS6-3 row, pinned BS6-3 curve).
python -P research/scripts_2026-11-28/gravel_gap.py -> cache/gravel_gap.csv
"""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'src'); sys.path.insert(0, 'research')
from common import emd, COLS
from scorecard import SCORED

rd = lambda p: pd.read_csv(p).rename(columns=str).set_index('sample_id')[COLS]
F2 = rd('subs/final_w4_s0.56_ens_c0.2,0.63_top_g2w0_s20sam_c63_grfine.csv')
S = 'HPC_Airbus BS6-3'; ns = ['HPC_Audorfring', 'HPC_Muenster_BS6_9_0-10m', 'HPC_Testfeld Lidl WHV']
fit = pd.read_csv('cache/bs63_fit.csv').iloc[0]
t = F2.loc[S].values.astype(float).copy(); t[4:8] = [fit['0.2'], fit['0.63'], fit['2'], fit['6.3']]   # fines as in our rule (not pinned by the scores)
NB = {'swathiha': 19.42515, 'wangyiz': 19.69802, 'sadamtorres': 20.39573, 'takahito': 36.18733}
rows = []
for k, sc in SCORED.items():
    f = rd(f'subs/{k}.csv'); e = emd(f.loc[[S]].values.astype(float), t[None])[0]
    rows.append(dict(file=k[:46], who='own', score=sc, bs63_err=e, gravel_sum=3 * sc - e, **{c + s[4:7]: f.at[s, c] for s in ns for c in ('2', '20', '63')}))
for p in sorted(glob.glob('research/nb_outputs/**/*.csv', recursive=True)):
    b = os.path.basename(os.path.dirname(p)); who = [k for k in NB if b.lower().startswith(k[:6])]
    if not who or 'submission' not in os.path.basename(p):
        continue
    f = rd(p); e = emd(f.loc[[S]].values.astype(float), t[None])[0]
    rows.append(dict(file=(who[0] + '/' + os.path.basename(p))[:46], who='nb', score=NB[who[0]], bs63_err=e, gravel_sum=3 * NB[who[0]] - e,
                     **{c + s[4:7]: f.at[s, c] for s in ns for c in ('2', '20', '63')}))
D = pd.DataFrame(rows); D.to_csv('cache/gravel_gap.csv', index=False)
pd.set_option('display.width', 260)
print('pinned BS6-3 (diagnostic): 0.2 / 0.63 / 2 / 6.3 mm =', np.round(t[4:8], 1).tolist())
print(D.sort_values('gravel_sum').round(1).to_string(index=False))
print('note: a notebook has several files on disk; only the one that was actually scored gives a valid gravel_sum.')
