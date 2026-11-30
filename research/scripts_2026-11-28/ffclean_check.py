"""Check B and the prediction for the one-change test ff=clean (diagnostic; reads subs/ only).
python -P research/scripts_2026-11-28/ffclean_check.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
import numpy as np, pandas as pd
from common import COLS, SUBS, CACHE, Y, emd

rt = pd.read_csv(os.path.join(CACHE, 'route_test.csv')); PUB = rt['sample'].tolist()[:3]
w = np.diff(np.log10([float(c) for c in COLS]))
for fam, sc in (('ens', 17.75340), ('dino', 18.26091)):
    a = pd.read_csv(os.path.join(SUBS, f'final_w4_s0.56_{fam}_c0.2,0.63_top_g2w0_s20sam_c63_grfine.csv')).set_index('sample_id')[COLS]
    b = pd.read_csv(os.path.join(SUBS, f'final_w4_s0.56_{fam}_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine.csv')).set_index('sample_id')[COLS]
    d = (a - b)
    rows = [s for s in a.index if d.loc[s].abs().sum() > 1e-9]; cols = [c for c in COLS if d[c].abs().sum() > 1e-9]
    full = pd.Series(emd(a.values, b.values), a.index)             # EMD between old and new row = the most a row can gain or lose
    pub = [s for s in PUB if s in rows]
    print(f'{fam}: rows moved {len(rows)} (public {len(pub)}), columns moved {cols}, sand-routed {int(rt.sand.sum())}')
    print('   per-row distance old-new:', full[rows].round(3).tolist())
    g = float(full[pub].sum())
    print(f'   public: scored {sc:.5f}; if the truth is 0 in the moved columns {sc - g / 3:.5f}; if the truth equals the old row {sc + g / 3:.5f}')
    print(f'   private sands: up to {full[[s for s in rows if s not in pub]].sum():.2f} summed EMD = {full[[s for s in rows if s not in pub]].sum() / 7:.2f} private points')
# train evidence: the soils the lab measured without a sedimentation test
z = Y[(Y['0.063'] < 5)][['0.002', '0.0063', '0.02', '0.063', '2']]
print(z.round(2).to_string())
