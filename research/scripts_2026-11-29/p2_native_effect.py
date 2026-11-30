"""Brainstorm of 11-29 evening: what would the sand rows' 2 mm value from the native-resolution stone measurement
(subs/final_fines_native_grav.csv, written by final.py write) change in each final?  Under top=p2 the 0.2 and 0.63 mm
values follow the 2 mm value, so the rows are recomputed here by rescaling; no file is written.
The public sand's line uses its score-implied values (20.11 / 83.00 / 96.71) and is a diagnostic.
python -P research/scripts_2026-11-29/p2_native_effect.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
from common import COLS, emd, Y
from sandprior import CLEAN
rd = lambda n: pd.read_csv(os.path.join(ROOT, 'subs', n + '.csv')).set_index('sample_id')[COLS].astype(float)
RT = pd.read_csv(os.path.join(ROOT, 'cache', 'route_test.csv'), encoding='utf-8').set_index('sample'); sands = list(RT.index[RT.sand == 1]); PUBLIC = 'HPC_Airbus BS6-3'; priv = [s for s in sands if s != PUBLIC]
N = rd('final_fines_native_grav'); B = rd('final_fines_grav'); pd.set_option('display.width', 220)
print(f'2 mm value of the seven routed sands: now mean {B.loc[sands, "2"].mean():.2f} (range {B.loc[sands, "2"].min():.1f} to {B.loc[sands, "2"].max():.1f}), native mean {N.loc[sands, "2"].mean():.2f} ({N.loc[sands, "2"].min():.1f} to {N.loc[sands, "2"].max():.1f})'
      f' | clean train sand label {float(CLEAN["2"].median()):.1f} | 11 sandy train soils, label median {float(Y[Y["2"] >= 85]["2"].median()):.1f}')
w = {c: np.log10(float(COLS[COLS.index(c) + 1]) / float(c)) for c in ('0.2', '0.63', '2')}; truth = {'0.2': 20.11, '0.63': 83.00, '2': 96.71}
for name, fn, score in (('first final (CNN family)', 'final_w4_s0.56_ens_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine', 17.44042), ('second final (DINO family)', 'final_w4_ssize_dino_c0.2,0.63_top_ffclean_g2w0_s20long_c63_grfine', 17.20046)):
    F = rd(fn); G = F.copy(); f, p_old, p_new = F.loc[sands, '0.063'], F.loc[sands, '2'], N.loc[sands, '2']
    for c in ('0.2', '0.63'):
        G.loc[sands, c] = f + (p_new - f) * (F.loc[sands, c] - f) / (p_old - f)
    G.loc[sands, '2'] = p_new; G.loc[sands, ['6.3', '20', '63']] = np.maximum(G.loc[sands, ['6.3', '20', '63']].values, p_new.values[:, None])
    mv = pd.Series(emd(F.loc[sands].values, G.loc[sands].values), index=sands); err = lambda H: sum(w[c] * abs(H.at[PUBLIC, c] - truth[c]) for c in w)
    print(f'--- {name}'); print(pd.DataFrame({'2 mm now': p_old, '2 mm native': p_new, '0.63 now': F.loc[sands, '0.63'], '0.63 new': G.loc[sands, '0.63'], 'row moves (EMD)': mv}).round(2).to_string())
    print(f'    six private sands move {mv[priv].sum():.2f} EMD = {mv[priv].sum() / 7:.2f} private points | public sand row error {err(F):.2f} -> {err(G):.2f} EMD; public score {score:.5f} -> about {score + (err(G) - err(F)) / 3:.2f}')
