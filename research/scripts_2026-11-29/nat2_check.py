"""Ledger row 24: the file built with w4.py nat2=1 against the second final it would replace.
Prints the from-scratch native caches against the earlier from-scratch run, which cells differ, each sand's 2 mm value
and row movement, and the public score the new file should get (additivity: among the public soils only the public
sand's row changes; its score-implied values are 20.11 / 83.00 / 96.71, research/scripts_2026-11-27/bs63_fit.py).
Diagnostic: nothing here enters a file.   python -P research/scripts_2026-11-29/nat2_check.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
from common import COLS, emd
for p in ('14', '19.5'):
    a, b = (pd.read_pickle(os.path.join(ROOT, d, f'stereo_{p}_test_8-2.5-0.8-0.25.pkl')) for d in ('cache/native_scratch', 'repro/cache')); num = [c for c in a.columns if a[c].dtype.kind == 'f']
    print(f'native cache {p} px/mm, from scratch 11-29 against from scratch 11-26: shapes {a.shape} {b.shape}, max abs difference {float(np.nanmax(np.abs(a[num].values - b[num].values))):.2e}')
OLD, NEW = 'final_w4_ssize_dino_c0.2,0.63_top_ffclean_g2w0_s20long_c63_grfine', 'final_w4_ssize_dino_c0.2,0.63_top_nat2_ffclean_g2w0_s20long_c63_grfine'
rd = lambda n: pd.read_csv(os.path.join(ROOT, 'subs', n + '.csv')).set_index('sample_id')[COLS].astype(float)
A, B = rd(OLD), rd(NEW); RT = pd.read_csv(os.path.join(ROOT, 'cache', 'route_test.csv'), encoding='utf-8').set_index('sample'); sands = list(RT.index[RT.sand == 1])
dif = (A - B).abs() > 1e-9; cells = [(s, c) for s in A.index for c in COLS if dif.at[s, c]]
print(f'{len(cells)} cells differ; outside the sand rows\' 0.2 / 0.63 / 2 mm columns: {[x for x in cells if not (x[0] in sands and x[1] in ("0.2", "0.63", "2"))]}')
mv = pd.Series(emd(A.loc[sands].values, B.loc[sands].values), index=sands)
T = pd.DataFrame({'2 mm old': A.loc[sands, '2'], '2 mm new': B.loc[sands, '2'], '0.2 old': A.loc[sands, '0.2'], '0.2 new': B.loc[sands, '0.2'], '0.63 old': A.loc[sands, '0.63'], '0.63 new': B.loc[sands, '0.63'], 'row moves (EMD)': mv})
pd.set_option('display.width', 200); print(T.round(3).to_string())
PUBLIC = 'HPC_Airbus BS6-3'; priv = [s for s in sands if s != PUBLIC]; w = {c: np.log10(float(COLS[COLS.index(c) + 1]) / float(c)) for c in ('0.2', '0.63', '2')}; truth = {'0.2': 20.11, '0.63': 83.00, '2': 96.71}
err = lambda F: sum(w[c] * abs(F.at[PUBLIC, c] - truth[c]) for c in w)
print(f'2 mm value of the seven sands: mean {A.loc[sands, "2"].mean():.2f} -> {B.loc[sands, "2"].mean():.2f} | six private sands move {mv[priv].sum():.3f} EMD in total = {mv[priv].sum() / 7:.3f} private points')
print(f'public sand row: error in the three columns {err(A):.3f} -> {err(B):.3f} EMD; predicted public score {17.20046 + (err(B) - err(A)) / 3:.4f} (old file 17.20046; bound by construction +-{mv[PUBLIC] / 3:.3f})')
