"""Diagnostic (reads cache/ only): does each sand-routed test soil respond to magnification the way sieved sands do?
A reader that measures grain size shifts its ln d50 by -ln(zoom) when a tile is magnified by 'zoom' (slope -1 in ln-ln).
Per soil and model: slope of the median reading against ln(zoom). SandSnap tiles give the reference response.
Silty or cohesive soil has no resolved grains, so its response should differ; the non-sand-routed soils are the contrast.
python -P research/scripts_2026-11-28/zoom_by_soil.py   -> cache/zoom_by_soil.csv
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
import numpy as np, pandas as pd
from common import CACHE

rt = pd.read_csv(os.path.join(CACHE, 'route_test.csv')).set_index('sample')
out = {}
for name in ('kaggle_dino', 'kaggle_dino2', 'kaggle_cnn3'):
    p = os.path.join(CACHE, name, 'zoom.csv')
    if not os.path.exists(p):
        continue
    z = pd.read_csv(p); z = z[z.R == 14.0]
    col = 'mu_p'
    def slope(g):
        m = g.groupby('zoom')[col].median()
        return np.polyfit(np.log(m.index.values), m.values, 1)[0] if len(m) > 1 else np.nan
    ss = z[z.src == 'ss']
    ref = slope(ss)
    per_tile = ss.groupby('key').apply(lambda g: np.polyfit(np.log(g.zoom), g[col], 1)[0] if g.zoom.nunique() > 1 else np.nan).dropna()
    comp = z[z['sample'].notna()]
    s = comp.groupby('sample').apply(slope)
    out[name] = s
    print(f'{name}: zooms {sorted(z.zoom.unique())} | SandSnap slope {ref:.2f} (per tile: median {per_tile.median():.2f}, 5-95 % {per_tile.quantile(.05):.2f} to {per_tile.quantile(.95):.2f}) | comp soils {len(s)}')
T = pd.DataFrame(out); T['sand'] = rt.sand.reindex(T.index); T = T.sort_values(['sand', T.columns[0]], ascending=[False, True])
T.round(3).to_csv(os.path.join(CACHE, 'zoom_by_soil.csv'))
T.index = [f'soil{i}' if False else x for i, x in enumerate(T.index)]
print(T.round(2).to_string())
