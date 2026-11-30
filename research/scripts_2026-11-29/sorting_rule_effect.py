"""Ledger row 20, follow-up: what would the offered rule  sorting = 0.46 + b * ln(size / 0.21 mm)  change in the files?
b = 0.166 from SandSnap (sorting_trend_ss.py); level and reference size from the clean train sand's label (computed here).
Recomputes the sand rows' 0.2 and 0.63 mm values of each final with the rule and prints how far each row moves.
The public sand's line is a diagnostic (its values are implied by our own scores); nothing here enters a file.
python -P research/scripts_2026-11-29/sorting_rule_effect.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
from scipy.stats import norm
from common import Y, COLS, emd
B = 0.166
h = Y.loc['H616']; f0, p0 = h['0.063'], h['2']; z2, z6 = norm.ppf((h['0.2'] - f0) / (p0 - f0)), norm.ppf((h['0.63'] - f0) / (p0 - f0))
s_ref = (np.log(0.63) - np.log(0.2)) / (z6 - z2); mu_ref = np.log(0.2) - z2 * s_ref
print(f'clean train sand: two-point sorting {s_ref:.3f} at a median size of {np.exp(mu_ref):.3f} mm')
st = pd.read_csv(os.path.join(ROOT, 'cache', 'stack_d50_test.csv'), encoding='utf-8').set_index('sample'); RT = pd.read_csv(os.path.join(ROOT, 'cache', 'route_test.csv'), encoding='utf-8').set_index('sample'); sands = list(RT.index[RT.sand == 1])
PUBLIC = 'HPC_Airbus BS6-3'; pd.set_option('display.width', 220)
for name, col, fn in (('first final (CNN family)', 'ens', 'final_w4_s0.56_ens_c0.2,0.63_top_ffclean_g2w0_s20sam_c63_grfine'), ('second final (DINO family)', 'dino', 'final_w4_s0.56_dino_c0.2,0.63_top_ffclean_g2w0_s20long_c63_grfine')):
    F = pd.read_csv(os.path.join(ROOT, 'subs', fn + '.csv')).set_index('sample_id')[COLS].astype(float); G = F.copy(); mu = st.loc[sands, col]
    chk = F.loc[sands, '0.063'] + (F.loc[sands, '2'] - F.loc[sands, '0.063']) * norm.cdf((np.log(0.2) - mu) / 0.56)
    sig = s_ref + B * (mu - mu_ref)
    for c in ('0.2', '0.63'):
        G.loc[sands, c] = F.loc[sands, '0.063'] + (F.loc[sands, '2'] - F.loc[sands, '0.063']) * norm.cdf((np.log(float(c)) - mu) / sig)
    mv = pd.Series(emd(F.loc[sands].values, G.loc[sands].values), index=sands)
    T = pd.DataFrame({'size mm': np.exp(mu), 'sorting': sig, '0.2 now': F.loc[sands, '0.2'], '0.2 rule': G.loc[sands, '0.2'], '0.63 now': F.loc[sands, '0.63'], '0.63 rule': G.loc[sands, '0.63'], 'row moves (EMD)': mv})
    print(f'--- {name}: check of the formula against the file at 0.2 mm, max difference {float((chk - F.loc[sands, "0.2"]).abs().max()):.3f}'); print(T.round(2).to_string())
    priv = [s for s in sands if s != PUBLIC]
    print(f'    six private sands move {mv[priv].sum():.2f} EMD in total = {mv[priv].sum() / 7:.2f} private points | public sand (diagnostic, implied 20.11 / 83.00): error now {0.498 * (abs(F.at[PUBLIC, "0.2"] - 20.11) + abs(F.at[PUBLIC, "0.63"] - 83.0)):.2f} EMD, with the rule {0.498 * (abs(G.at[PUBLIC, "0.2"] - 20.11) + abs(G.at[PUBLIC, "0.63"] - 83.0)):.2f} EMD')
