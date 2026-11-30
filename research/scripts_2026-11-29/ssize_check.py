"""Ledger row 22: the file built with w4.py sigma=size against the second final it would replace.
Prints which cells differ, each sand's sorting and row movement, and the public score the new file should get
(additivity: among the public soils only the public sand's row changes; its 0.2 / 0.63 mm values implied by our own
scored pairs are 20.11 / 83.00, research/scripts_2026-11-27/bs63_fit.py).  Diagnostic: nothing here enters a file.
python -P research/scripts_2026-11-29/ssize_check.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
from common import COLS, emd
from sortrule import sigma_of
OLD, NEW = 'final_w4_s0.56_dino_c0.2,0.63_top_ffclean_g2w0_s20long_c63_grfine', 'final_w4_ssize_dino_c0.2,0.63_top_ffclean_g2w0_s20long_c63_grfine'
rd = lambda n: pd.read_csv(os.path.join(ROOT, 'subs', n + '.csv')).set_index('sample_id')[COLS].astype(float)
A, B = rd(OLD), rd(NEW); RT = pd.read_csv(os.path.join(ROOT, 'cache', 'route_test.csv'), encoding='utf-8').set_index('sample'); sands = list(RT.index[RT.sand == 1])
dif = (A - B).abs() > 1e-9; cells = [(s, c) for s in A.index for c in COLS if dif.at[s, c]]
print(f'{len(cells)} cells differ; outside the sand rows\' 0.2 / 0.63 mm columns: {[x for x in cells if not (x[0] in sands and x[1] in ("0.2", "0.63"))]}')
mu = pd.read_csv(os.path.join(ROOT, 'cache', 'stack_d50_test.csv'), encoding='utf-8').set_index('sample').loc[sands, 'dino']; mv = pd.Series(emd(A.loc[sands].values, B.loc[sands].values), index=sands)
T = pd.DataFrame({'size mm': np.exp(mu), 'sorting': sigma_of(mu), '0.2 old': A.loc[sands, '0.2'], '0.2 new': B.loc[sands, '0.2'], '0.63 old': A.loc[sands, '0.63'], '0.63 new': B.loc[sands, '0.63'], 'row moves (EMD)': mv})
pd.set_option('display.width', 200); print(T.round(3).to_string())
PUBLIC = 'HPC_Airbus BS6-3'; priv = [s for s in sands if s != PUBLIC]; w02, w063 = np.log10(0.63 / 0.2), np.log10(2 / 0.63); t02, t063 = 20.11, 83.00
err = lambda F: w02 * abs(F.at[PUBLIC, '0.2'] - t02) + w063 * abs(F.at[PUBLIC, '0.63'] - t063)
print(f'six private sands move {mv[priv].sum():.3f} EMD in total = {mv[priv].sum() / 7:.3f} private points')
print(f'public sand row: error in the two columns {err(A):.3f} -> {err(B):.3f} EMD; predicted public score {17.20642 + (err(B) - err(A)) / 3:.4f} (old file 17.20642; the implied values are known to two decimals, so +-0.004)')
