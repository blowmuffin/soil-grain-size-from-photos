"""Diagnostic only (nothing here may enter a file): what the scored pair 'ridge baseline' (74.32357) and
'ridge + clean-sand fines rule' (57.11076) says about the fines columns of the public sand.
The two files differ on the public set in one row only, so 3 x (score difference) is that row's EMD change.
With the score-derived 0.2 / 0.63 / 2 mm values of that row (bs63_fit.py) the rest is the fines columns' share.
python -P research/scripts_2026-11-28/bs63_fines.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
import numpy as np, pandas as pd
from common import COLS, SUBS, CACHE

PUB = pd.read_csv(os.path.join(CACHE, 'route_test.csv'))['sample'].tolist()[:3]   # file order: the three public soils come first
a = pd.read_csv(os.path.join(SUBS, 'sub_ridge_1.42_tex_a30.csv')).set_index('sample_id')[COLS]
b = pd.read_csv(os.path.join(SUBS, 'sub_ridge_1.42_tex_a30_sandprior.csv')).set_index('sample_id')[COLS]
obs = 3 * (57.11076 - 74.32357)
ch = (a - b).abs().sum(axis=1)
print('rows changed:', [s for s in a.index if ch[s] > 1e-9])
s = [x for x in PUB if ch[x] > 1e-9]
assert len(s) == 1, s
s = s[0]
d = np.array([float(c) for c in COLS]); w = np.diff(np.log10(d))          # left-rectangle weights of the first 10 columns
old, new = a.loc[s].values, b.loc[s].values
print(pd.DataFrame({'old': old, 'new': new}, index=COLS).T.round(2).to_string())
known = {'0.2': 20.1, '0.63': 83.0, '2': 96.7}                            # score-derived, diagnostic
k = 0.0
for c, t in known.items():
    i = COLS.index(c); k += w[i] * (abs(t - new[i]) - abs(t - old[i]))
coarse = sum(w[i] * abs(new[i] - old[i]) for i in range(7, 10))
fin = [0, 1, 2, 3]
mx = -sum(w[i] * (old[i] - new[i]) for i in fin)                          # change if truth <= new in all four
print(f'observed change {obs:.3f} | from 0.2/0.63/2 mm {k:.3f} | coarse columns moved by {coarse:.3f}')
print(f'left for the four fines columns {obs - k:.3f} | if truth <= rule everywhere {mx:.3f}')
ex = (obs - k) - mx                                                       # > 0: truth above the rule somewhere
print(f'excess {ex:.3f} EMD  => sum over fines columns of (truth - rule), where truth is above the rule: {ex / (2 * w[0]):.2f} points')
print('rule row sums to', round(new[fin].sum(), 2), '; a truth with twice the rule at every column would give an excess of', round(2 * w[0] * new[fin].sum(), 2))
